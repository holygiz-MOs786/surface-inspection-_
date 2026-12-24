"""Procedural generator for SYNTHETIC metal-surface images.

Nothing here is real inspection data. Every image is drawn by code, with random
brush texture, lighting and sensor noise, then a defect is added on top.
The generator also returns the true defect box, so localisation can be measured.
"""
from __future__ import annotations

import cv2
import numpy as np

SIZE = 256
CLASSES = ("normal", "scratch", "pitting", "rough")


def _base(rng: np.random.Generator) -> np.ndarray:
    """Brushed metal plate with uneven lighting."""
    level = rng.uniform(115, 180)
    noise = rng.normal(0, 1, (SIZE * 2, SIZE * 2)).astype(np.float32)
    length = int(rng.integers(15, 60))
    streaks = cv2.blur(noise, (length, 1))
    streaks /= streaks.std() + 1e-6
    angle = rng.normal(0, 6)
    m = cv2.getRotationMatrix2D((SIZE, SIZE), angle, 1.0)
    streaks = cv2.warpAffine(streaks, m, (SIZE * 2, SIZE * 2), borderMode=cv2.BORDER_REFLECT)
    streaks = streaks[SIZE // 2: SIZE // 2 + SIZE, SIZE // 2: SIZE // 2 + SIZE]
    img = level + streaks * rng.uniform(3.0, 8.0)

    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / SIZE - 0.5
    theta = rng.uniform(0, 2 * np.pi)
    img += (np.cos(theta) * xx + np.sin(theta) * yy) * rng.uniform(5, 45)
    cx, cy = rng.uniform(-0.3, 0.3, 2)
    img += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.15) * rng.uniform(0, 22)
    return img.astype(np.float32)


def _dust(img, rng):
    """Harmless specks, so that 'normal' is not perfectly clean."""
    for _ in range(int(rng.integers(0, 5))):
        x, y = rng.integers(8, SIZE - 8, 2)
        layer = np.zeros_like(img)
        cv2.circle(layer, (int(x), int(y)), 1, 1.0, -1, cv2.LINE_AA)
        img += layer * rng.uniform(-22, 22)
    return img


def _box(mask):
    ys, xs = np.where(mask > 0.15)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def _scratch(img, rng):
    mask = np.zeros_like(img)
    for _ in range(int(rng.integers(1, 4))):
        n = 24
        length = rng.uniform(70, 210)
        ang = rng.uniform(0, np.pi)
        cx, cy = rng.uniform(60, SIZE - 60, 2)
        t = np.linspace(-0.5, 0.5, n)
        bend = rng.uniform(-25, 25) * (t ** 2)
        x = cx + np.cos(ang) * t * length - np.sin(ang) * bend
        y = cy + np.sin(ang) * t * length + np.cos(ang) * bend
        pts = np.stack([x, y], 1).round().astype(np.int32)
        layer = np.zeros_like(img)
        cv2.polylines(layer, [pts], False, 1.0, int(rng.integers(1, 4)), cv2.LINE_AA)
        depth = rng.uniform(22, 70) * (1 if rng.random() < 0.6 else -1)
        img += layer * depth
        # Burr edge beside the groove, as raking light would show it.
        img -= np.roll(layer, 2, axis=0) * depth * 0.35
        mask = np.maximum(mask, layer)
    return img, mask


def _pitting(img, rng):
    mask = np.zeros_like(img)
    cx, cy = rng.uniform(60, SIZE - 60, 2)
    spread = rng.uniform(18, 60)
    for _ in range(int(rng.integers(3, 16))):
        x, y = np.clip(rng.normal((cx, cy), spread), 10, SIZE - 10)
        r = rng.uniform(2.5, 10)
        layer = np.zeros_like(img)
        cv2.ellipse(layer, (int(x), int(y)), (max(2, int(r)), max(2, int(r * rng.uniform(0.6, 1)))),
                    float(rng.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.2)
        depth = rng.uniform(25, 75)
        img -= layer * depth
        img += np.roll(layer, (2, 2), (0, 1)) * depth * 0.3
        mask = np.maximum(mask, layer)
    return img, mask


def _rough(img, rng):
    grain = np.zeros_like(img)
    for sigma, w in ((1.0, 1.0), (2.2, 0.9), (4.5, 0.6)):
        n = cv2.GaussianBlur(rng.normal(0, 1, img.shape).astype(np.float32), (0, 0), sigma)
        grain += w * n / (n.std() + 1e-6)
    grain /= grain.std() + 1e-6
    img += grain * rng.uniform(8, 24)
    return img, None


def generate(label: str, seed: int):
    """Return (uint8 grayscale image, defect box or None) for one label and seed."""
    if label not in CLASSES:
        raise ValueError(f"Unknown synthetic class: {label}")
    rng = np.random.default_rng([CLASSES.index(label), seed])
    img = _dust(_base(rng), rng)
    mask = None
    if label == "scratch":
        img, mask = _scratch(img, rng)
    elif label == "pitting":
        img, mask = _pitting(img, rng)
    elif label == "rough":
        img, mask = _rough(img, rng)
    img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.3, 0.9)))
    img += rng.normal(0, rng.uniform(1.5, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), (_box(mask) if mask is not None else None)
