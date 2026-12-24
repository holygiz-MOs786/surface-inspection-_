"""A small convolutional network in plain NumPy: real forward pass, real backprop, Adam.

Chosen over TensorFlow/PyTorch so that the app installs fast and stays inside
Streamlit Community Cloud's memory. It is compact on purpose and CPU-only.

Layout: 96x96 -> [conv, ReLU, max-pool] x3 (8, 16, 32 filters)
        -> global average + global max pooling -> softmax
"""
from __future__ import annotations

import numpy as np

from . import processing as ip

INPUT = 96


def prepare(img):
    x = ip.resize(ip.to_gray(img), INPUT).astype(np.float32)
    return (x - x.mean()) / 20.0  # fixed scale keeps roughness information


class Conv:
    def __init__(self, cin, cout, k, rng):
        self.k = k
        self.W = (rng.normal(0, np.sqrt(2 / (cin * k * k)), (cin * k * k, cout))).astype(np.float32)
        self.b = np.zeros(cout, np.float32)

    def forward(self, x):  # x: N,H,W,C
        p = self.k // 2
        self.shape = x.shape
        xp = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
        n, h, w, c = x.shape
        cols = np.empty((n, h, w, self.k * self.k, c), x.dtype)
        for i in range(self.k):
            for j in range(self.k):
                cols[:, :, :, i * self.k + j] = xp[:, i:i + h, j:j + w]
        self.cols = cols.reshape(-1, self.k * self.k * c)
        return (self.cols @ self.W + self.b).reshape(n, h, w, -1)

    def backward(self, g):
        n, h, w, c = self.shape
        p, k = self.k // 2, self.k
        flat = g.reshape(-1, g.shape[-1])
        self.dW, self.db = self.cols.T @ flat, flat.sum(0)
        d = (flat @ self.W.T).reshape(n, h, w, k * k, c)
        out = np.zeros((n, h + 2 * p, w + 2 * p, c), g.dtype)
        for i in range(k):
            for j in range(k):
                out[:, i:i + h, j:j + w] += d[:, :, :, i * k + j]
        return out[:, p:p + h, p:p + w]


class ReLU:
    def forward(self, x):
        self.m = x > 0
        return x * self.m

    def backward(self, g):
        return g * self.m


class Pool:
    def forward(self, x):
        n, h, w, c = x.shape
        t = x.reshape(n, h // 2, 2, w // 2, 2, c).transpose(0, 1, 3, 5, 2, 4).reshape(n, h // 2, w // 2, c, 4)
        self.idx = t.argmax(-1)
        return np.take_along_axis(t, self.idx[..., None], -1)[..., 0]

    def backward(self, g):
        n, h, w, c = g.shape
        t = np.zeros((n, h, w, c, 4), g.dtype)
        np.put_along_axis(t, self.idx[..., None], g[..., None], -1)
        return t.reshape(n, h, w, c, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(n, h * 2, w * 2, c)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class SmallCNN:
    def __init__(self, n_classes, seed=0):
        rng = np.random.default_rng(seed)
        self.convs = [Conv(1, 8, 5, rng), Conv(8, 16, 3, rng), Conv(16, 32, 3, rng)]
        self.layers = []
        for c in self.convs:
            self.layers += [c, ReLU(), Pool()]
        self.W = rng.normal(0, 0.05, (64, n_classes)).astype(np.float32)
        self.b = np.zeros(n_classes, np.float32)
        self.temperature = 1.0

    # --- forward / backward -------------------------------------------------
    def logits(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        self.maps = x
        n, h, w, c = x.shape
        flat = x.reshape(n, h * w, c)
        self.argmax = flat.argmax(1)
        self.feat = np.concatenate([flat.mean(1), flat.max(1)], 1)
        return self.feat @ self.W + self.b

    def _to_maps(self, dfeat):
        n, h, w, c = self.maps.shape
        g = np.repeat(dfeat[:, None, :c] / (h * w), h * w, 1)
        np.put_along_axis(g, self.argmax[:, None, :], np.take_along_axis(g, self.argmax[:, None, :], 1) + dfeat[:, None, c:], 1)
        return g.reshape(n, h, w, c)

    def loss_and_grads(self, x, y):
        p = softmax(self.logits(x))
        n = len(y)
        loss = -np.log(p[np.arange(n), y] + 1e-9).mean()
        d = p.copy()
        d[np.arange(n), y] -= 1
        d /= n
        grads = [self.feat.T @ d, d.sum(0)]
        g = self._to_maps(d @ self.W.T)
        for layer in reversed(self.layers):
            g = layer.backward(g)
        for c in self.convs:
            grads += [c.dW, c.db]
        return loss, grads

    def params(self):
        out = [self.W, self.b]
        for c in self.convs:
            out += [c.W, c.b]
        return out

    # --- training -----------------------------------------------------------
    def fit(self, X, y, Xv, yv, epochs=20, lr=3e-3, batch=16, seed=0, on_epoch=None):
        rng = np.random.default_rng(seed)
        ps = self.params()
        m, v = [np.zeros_like(p) for p in ps], [np.zeros_like(p) for p in ps]
        best, best_loss, step, history = None, np.inf, 0, []
        X, Xv = X[..., None], Xv[..., None]
        for ep in range(epochs):
            order, losses = rng.permutation(len(X)), []
            rate = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
            for s in range(0, len(X), batch):
                idx = order[s:s + batch]
                xb = X[idx]
                if rng.random() < 0.5:
                    xb = xb[:, ::-1]
                if rng.random() < 0.5:
                    xb = xb[:, :, ::-1]
                loss, grads = self.loss_and_grads(xb, y[idx])
                losses.append(loss)
                step += 1
                for i, (p, g) in enumerate(zip(ps, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    p -= rate * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
            pv = self.predict_proba(Xv[..., 0])
            vl = float(-np.log(pv[np.arange(len(yv)), yv] + 1e-9).mean())
            history.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_loss": vl,
                            "val_accuracy": float((pv.argmax(1) == yv).mean())})
            if vl < best_loss:
                best_loss, best = vl, [p.copy() for p in ps]
            if on_epoch:
                on_epoch(history[-1], epochs)
        for p, b in zip(ps, best):
            p[...] = b
        self._release()
        return history

    def predict_proba(self, X, batch=32):
        X = np.asarray(X, np.float32)[..., None]
        return np.concatenate([softmax(self.logits(X[i:i + batch]).astype(np.float64)) for i in range(0, len(X), batch)])

    def grad_cam(self, x, cls):
        """Where the network looked: gradient-weighted sum of the last feature maps."""
        self.logits(np.asarray(x, np.float32)[None, ..., None])
        d = self._to_maps(self.W[:, cls][None])
        cam = np.maximum((self.maps[0] * d[0].mean((0, 1))).sum(-1), 0)
        return cam / (cam.max() + 1e-9)

    def _release(self):
        """Drop cached activations so the model is small to keep and export."""
        for c in self.convs:
            c.cols = None
