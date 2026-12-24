"""One inspection: predict, apply rules, localise, and produce a PASS/FAIL result."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np

from . import processing as ip
from .dataset import pretty


@dataclass
class Rules:
    reject_labels: list = field(default_factory=lambda: ["scratch", "pitting", "rough"])
    reject_threshold: float = 0.50   # FAIL when total defect probability reaches this
    min_confidence: float = 0.55     # a PASS needs at least this confidence
    fail_when_unsure: bool = True
    use_area_limit: bool = False
    max_area_pct: float = 2.0
    min_brightness: int = 25
    max_brightness: int = 235
    sensitivity: float = 5.0


@dataclass
class Result:
    label: str
    confidence: float
    decision: str
    reason: str
    probabilities: dict
    defect_probability: float
    boxes: list
    area_pct: float
    brightness: float
    overlay: np.ndarray
    overlay_note: str
    milliseconds: float
    model: str


def decide(label, probs, area_pct, brightness, rules: Rules):
    """Pure rule engine. Returns (PASS/FAIL, reason)."""
    if not rules.min_brightness <= brightness <= rules.max_brightness:
        return "FAIL", f"Image quality: brightness {brightness:.0f} is outside {rules.min_brightness}-{rules.max_brightness}"
    p_bad = sum(p for c, p in probs.items() if c in rules.reject_labels)
    if p_bad >= rules.reject_threshold:
        return "FAIL", f"Defect probability {p_bad:.0%} reaches the {rules.reject_threshold:.0%} limit"
    if rules.use_area_limit and area_pct > rules.max_area_pct:
        return "FAIL", f"Marked area {area_pct:.1f}% is above the {rules.max_area_pct:.1f}% limit"
    if rules.fail_when_unsure and probs[label] < rules.min_confidence:
        return "FAIL", f"Not sure enough: {probs[label]:.0%} is below the {rules.min_confidence:.0%} minimum"
    return "PASS", f"Defect probability {p_bad:.0%} is below the {rules.reject_threshold:.0%} limit"


def inspect(img, model, rules: Rules) -> Result:
    t0 = time.perf_counter()
    gray = ip.to_gray(img)
    label, probs = model.predict(gray)
    boxes, mask = ip.localise(gray, rules.sensitivity)
    area = float((mask > 0).mean() * 100)
    bright = float(gray.mean())
    decision, reason = decide(label, probs, area, bright, rules)
    if label == "rough":
        boxes, overlay = [], ip.heat_overlay(gray, ip.roughness_map(gray))
        note = "Local roughness map. Roughness covers the whole surface, so there is no single box."
    elif label == "normal" and decision == "PASS":
        boxes, overlay = [], ip.highlight(gray, [], np.zeros_like(gray))
        note = "No highlight: the part was classified as normal."
    elif boxes:
        overlay = ip.highlight(gray, boxes, mask)
        note = f"{len(boxes)} region(s) differ from the local background."
    else:
        overlay = ip.highlight(gray, [], mask)
        note = "The model gave this category, but no separate region stood out to mark."
    p_bad = sum(p for c, p in probs.items() if c in rules.reject_labels)
    return Result(label, probs[label], decision, reason, probs, p_bad, boxes, area, bright, overlay, note,
                  (time.perf_counter() - t0) * 1000, model.kind)


def history_row(res: Result, image_name: str, source: str, actual: str = "") -> dict:
    return {"time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "source": source, "image": image_name,
            "category": pretty(res.label), "confidence": round(res.confidence, 4),
            "defect_probability": round(res.defect_probability, 4), "decision": res.decision, "reason": res.reason,
            "marked_regions": len(res.boxes), "model": res.model, "inspection_ms": round(res.milliseconds, 1),
            "known_label": pretty(actual) if actual else ""}


def rules_dict(rules: Rules) -> dict:
    return asdict(rules)
