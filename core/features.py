"""Feature extraction: HOG for the SVM, texture/surface features for Random Forest."""
from __future__ import annotations

import cv2
import numpy as np

from . import processing as ip


def hog(img, size=128, cell=16, bins=9):
    """Histogram of Oriented Gradients with 2x2-cell L2-Hys blocks.

    Written here instead of using cv2.HOGDescriptor because OpenCV 5 moved that
    class out of the main package.
    """
    g = ip.resize(ip.to_gray(img), size).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    pos = (ang % 180) / (180 / bins) - 0.5
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    n = size // cell
    cell_id = (np.arange(size) // cell)[:, None] * n + (np.arange(size) // cell)[None, :]
    hist = np.zeros(n * n * bins)
    for b, w in ((lo % bins, mag * (1 - frac)), ((lo + 1) % bins, mag * frac)):
        hist += np.bincount((cell_id * bins + b).ravel(), w.ravel(), n * n * bins)
    hist = hist.reshape(n, n, bins)
    blocks = np.concatenate([hist[:-1, :-1], hist[1:, :-1], hist[:-1, 1:], hist[1:, 1:]], axis=2)
    blocks /= np.sqrt((blocks ** 2).sum(2, keepdims=True) + 1e-3)
    blocks = np.minimum(blocks, 0.2)
    blocks /= np.sqrt((blocks ** 2).sum(2, keepdims=True) + 1e-3)
    return blocks.ravel().astype(np.float32)


def _glcm(gray, dx, dy, levels=16):
    q = (gray // (256 // levels)).astype(int)
    h, w = q.shape
    a, b = q[: h - dy, : w - dx], q[dy:, dx:]
    m = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels).astype(float)
    m = m + m.T
    m /= m.sum()
    i, j = np.mgrid[0:levels, 0:levels]
    mu = (i * m).sum()
    var = ((i - mu) ** 2 * m).sum()
    return {
        "contrast": ((i - j) ** 2 * m).sum(),
        "homogeneity": (m / (1 + np.abs(i - j))).sum(),
        "energy": np.sqrt((m ** 2).sum()),
        "correlation": ((i - mu) * (j - mu) * m).sum() / (var + 1e-9),
    }


def _lbp(gray):
    """Rotation-invariant uniform LBP histogram (10 bins)."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    ring = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    h, w = c.shape
    bits = np.stack([(g[y:y + h, x:x + w] >= c) for y, x in ring]).astype(np.uint8)
    changes = (bits != np.roll(bits, 1, axis=0)).sum(0)
    code = np.where(changes <= 2, bits.sum(0), 9)
    return np.bincount(code.ravel(), minlength=10) / code.size


def texture_features(img) -> dict[str, float]:
    """Named surface measurements, all taken on a 256 px copy."""
    g = ip.resize(ip.to_gray(img), 256)
    smooth = ip.blur(g, 5)
    f = {
        "brightness_mean": g.mean(),
        "contrast_std": g.std(),
        "laplacian_variance": cv2.Laplacian(smooth, cv2.CV_64F).var(),
        "edge_density": (cv2.Canny(smooth, 40, 110) > 0).mean(),
    }
    gx, gy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    f["gradient_x"], f["gradient_y"] = np.abs(gx).mean(), np.abs(gy).mean()
    f["gradient_peak"] = np.percentile(np.hypot(gx, gy), 99.5)
    for name, op in (("tophat", "Top-hat"), ("blackhat", "Black-hat")):
        m = ip.morphology(smooth, op, 25)
        f[f"{name}_mean"], f[f"{name}_peak"] = m.mean(), np.percentile(m, 99.7)
    local = ip.roughness_map(g) * 40
    f["local_std_mean"], f["local_std_spread"] = local.mean(), local.std()
    for tag, dx, dy in (("h", 3, 0), ("v", 0, 3)):
        for k, v in _glcm(g, dx, dy).items():
            f[f"glcm_{k}_{tag}"] = v
    for i, v in enumerate(_lbp(smooth)):
        f[f"lbp_{i}"] = v
    boxes, mask = ip.localise(g)
    f["defect_regions"] = len(boxes)
    f["defect_area_pct"] = (mask > 0).mean() * 100
    f["defect_largest_side"] = max((max(b[2:]) for b in boxes), default=0)
    longest = max(ip.find_contours(mask, 1), key=cv2.contourArea, default=None)
    f["defect_elongation"] = 0.0
    if longest is not None:
        a, b = cv2.minAreaRect(longest)[1]
        f["defect_elongation"] = max(a, b) / max(min(a, b), 1.0)
    return {k: float(v) for k, v in f.items()}


def texture_vector(img):
    return np.array(list(texture_features(img).values()), dtype=np.float32)
