"""OpenCV image-processing operations and defect localisation."""
from __future__ import annotations

import cv2
import numpy as np

MAX_SIDE = 1600


def decode(data: bytes) -> np.ndarray:
    """Decode bytes to a grayscale uint8 image. Raises ValueError if unreadable."""
    if not data:
        raise ValueError("File is empty")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Not a readable image (corrupted or unsupported format)")
    if min(img.shape) < 32:
        raise ValueError("Image is smaller than 32 pixels")
    if max(img.shape) > MAX_SIDE:
        s = MAX_SIDE / max(img.shape)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def decode_colour(data: bytes) -> np.ndarray:
    """RGB version for display, same size limits as decode()."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise ValueError("Not a readable image (corrupted or unsupported format)")
    if max(img.shape[:2]) > MAX_SIDE:
        s = MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize(img, size: int):
    interp = cv2.INTER_AREA if max(img.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def blur(img, kernel: int):
    k = max(1, int(kernel)) | 1
    return cv2.GaussianBlur(img, (k, k), 0)


def threshold(img, method="Otsu", value=127, block=31, c=5, invert=False):
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "Otsu":
        return cv2.threshold(img, 0, 255, mode | cv2.THRESH_OTSU)[1]
    if method == "Adaptive":
        return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, max(3, block) | 1, c)
    return cv2.threshold(img, value, 255, mode)[1]


def canny(img, low=50, high=150):
    return cv2.Canny(img, low, high)


MORPH = {
    "Erode": cv2.MORPH_ERODE, "Dilate": cv2.MORPH_DILATE, "Open": cv2.MORPH_OPEN,
    "Close": cv2.MORPH_CLOSE, "Gradient": cv2.MORPH_GRADIENT,
    "Top-hat": cv2.MORPH_TOPHAT, "Black-hat": cv2.MORPH_BLACKHAT,
}


def morphology(img, op="Open", kernel=5, iterations=1):
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    return cv2.morphologyEx(img, MORPH[op], se, iterations=iterations)


def find_contours(binary, min_area=20.0):
    found = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    return [c for c in found if cv2.contourArea(c) >= min_area]


def draw_contours(img, contours, boxes=False):
    out = cv2.cvtColor(to_gray(img), cv2.COLOR_GRAY2RGB)
    cv2.drawContours(out, contours, -1, (220, 60, 61), 2, cv2.LINE_AA)
    if boxes:
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(out, (x, y), (x + w, y + h), (244, 114, 48), 2)
    return out


def anomaly_map(gray: np.ndarray) -> np.ndarray:
    """Local deviation from the background, in robust standard deviations."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.3)
    background = cv2.medianBlur(g, 41)
    diff = g.astype(np.float32) - background.astype(np.float32)
    med = float(np.median(diff))
    mad = float(np.median(np.abs(diff - med))) * 1.4826
    return np.abs(diff - med) / max(mad, 1.5)


def localise(img: np.ndarray, sensitivity: float = 5.0, min_area: int = 25):
    """Find local defects by background subtraction. Returns boxes and a mask.

    Sizes are measured on a 256 px working copy and scaled back afterwards.
    """
    gray = to_gray(img)
    h, w = gray.shape
    small = resize(gray, 256)
    mask = (anomaly_map(small) > sensitivity).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    clean = np.zeros_like(mask)
    boxes = []
    for c in find_contours(mask, min_area):
        cv2.drawContours(clean, [c], -1, 255, -1)
        x, y, bw, bh = cv2.boundingRect(c)
        boxes.append((round(x * w / 256), round(y * h / 256), max(1, round(bw * w / 256)), max(1, round(bh * h / 256))))
    clean = cv2.resize(clean, (w, h), interpolation=cv2.INTER_NEAREST)
    return boxes, clean


def highlight(img, boxes, mask):
    out = cv2.cvtColor(to_gray(img), cv2.COLOR_GRAY2RGB)
    tint = out.copy()
    tint[mask > 0] = (220, 60, 61)
    out = cv2.addWeighted(tint, 0.55, out, 0.45, 0)
    t = max(1, round(min(out.shape[:2]) / 130))
    for x, y, w, h in boxes:
        cv2.rectangle(out, (x - 3, y - 3), (x + w + 3, y + h + 3), (244, 114, 48), t)
    return out


def heat_overlay(img, heat):
    """Overlay a 0..1 heat map on the image."""
    gray = to_gray(img)
    heat = np.clip(cv2.resize(heat.astype(np.float32), gray.shape[::-1], interpolation=cv2.INTER_CUBIC), 0, 1)
    colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), 0.55, colour, 0.45, 0)


def roughness_map(img):
    """Local standard deviation in a 17 px window, scaled to 0..1 (40 grey levels = 1)."""
    g = to_gray(img).astype(np.float32)
    mean = cv2.blur(g, (17, 17))
    var = cv2.blur(g * g, (17, 17)) - mean ** 2
    return np.clip(np.sqrt(np.maximum(var, 0)) / 40, 0, 1)


def measure(contour) -> dict:
    x, y, w, h = cv2.boundingRect(contour)
    a, b = cv2.minAreaRect(contour)[1]
    return {"area_px": round(float(cv2.contourArea(contour)), 1), "length_px": round(max(a, b), 1), "width_px": round(min(a, b), 1),
            "elongation": round(max(a, b) / max(min(a, b), 1.0), 1), "x": x, "y": y, "box_w": w, "box_h": h}
