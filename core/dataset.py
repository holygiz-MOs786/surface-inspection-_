"""Dataset records, integrity checks, splitting, import and export.

A dataset is a plain dict {image_id: record}. It lives in the browser session,
so nothing depends on a database or on writable disk.
"""
from __future__ import annotations

import csv
import hashlib
import io
import random
import re
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd

from . import processing as ip

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ZIP = ROOT / "data" / "sample_dataset.zip"
MANIFEST = ROOT / "data" / "sample_dataset_manifest.csv"
DEMO_DIR = ROOT / "data" / "demo_upload"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
UNLABELLED = "unlabelled"
SPLITS = ("train", "val", "test")
MAX_FILE = 10 * 1024 * 1024
MAX_UPLOAD_IMAGES = 500
MAX_UPLOAD_TOTAL = 150 * 1024 * 1024

DISPLAY = {"normal": "Normal", "scratch": "Scratch", "pitting": "Dents / pitting",
           "rough": "Rough surface", UNLABELLED: "Unlabelled"}


def pretty(label: str) -> str:
    return DISPLAY.get(label, label.replace("_", " ").capitalize())


def clean_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")[:40]


def pixel_hash(img) -> str:
    return hashlib.md5(str(img.shape).encode() + img.tobytes(), usedforsecurity=False).hexdigest()


def make_record(name: str, data: bytes, label: str, origin: str) -> dict:
    """Raises ValueError for unreadable images."""
    img = ip.decode(data)
    return {"name": name, "label": label or UNLABELLED, "origin": origin, "split": "",
            "hash": pixel_hash(img), "width": img.shape[1], "height": img.shape[0], "data": data}


def add_record(ds: dict, rec: dict) -> str | None:
    """Add unless the same pixels are already present. Returns the id or None."""
    key = rec["hash"][:12]
    if key in ds:
        return None
    ds[key] = rec
    return key


def load_sample(archive: Path = SAMPLE_ZIP, manifest: Path = MANIFEST):
    """Load the bundled images from one ZIP. Problems are reported, never fatal.

    One ZIP instead of 240 loose files, because GitHub's web page accepts at
    most 100 files per upload.
    """
    ds, issues = {}, []
    try:
        blob = archive.read_bytes()
    except OSError:
        return ds, [{"file": archive.name, "problem": "Sample dataset is missing. Upload images or restore the file."}]
    seen = set()
    for name, label, data, err in _iter_upload(archive.name, blob):
        seen.add(name)
        try:
            if err:
                raise ValueError(err)
            if add_record(ds, make_record(name, data, label, "synthetic")) is None:
                issues.append({"file": name, "problem": "Duplicate image, skipped"})
        except ValueError as e:
            issues.append({"file": name, "problem": str(e)})
    try:
        with open(manifest, newline="", encoding="utf-8") as f:
            issues += [{"file": r["filename"], "problem": "Listed in the manifest but missing"}
                       for r in csv.DictReader(f) if r.get("filename") not in seen]
    except OSError:
        issues.append({"file": manifest.name, "problem": "Manifest is missing (the images still work)"})
    assign_splits(ds)
    return ds, issues


def _iter_upload(name: str, data: bytes):
    """Yield (filename, folder label, bytes or None, error or None), opening ZIPs."""
    if not name.lower().endswith(".zip"):
        yield name, "", data, None
        return
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            total = 0
            for info in z.infolist():
                p = PurePosixPath(info.filename.replace("\\", "/"))
                if info.is_dir() or p.suffix.lower() not in EXTS or "__MACOSX" in p.parts:
                    continue
                total += info.file_size
                if info.file_size > MAX_FILE:
                    yield p.name, "", None, "Larger than 10 MB"
                    continue
                if total > MAX_UPLOAD_TOTAL:
                    yield p.name, "", None, "ZIP is too large when unpacked, stopped here"
                    return
                try:
                    yield p.name, clean_label(p.parent.name), z.read(info), None
                except Exception as e:  # damaged or encrypted member
                    yield p.name, "", None, f"Could not unpack: {e}"
    except zipfile.BadZipFile:
        yield name, "", None, "Not a valid ZIP file"


def import_files(ds: dict, files, default_label: str = UNLABELLED):
    """files: iterable of (name, bytes). Returns (added ids, issues)."""
    added, issues = [], []
    for fname, data in files:
        for name, folder_label, blob, err in _iter_upload(fname, data):
            if err is None and len(blob) > MAX_FILE:
                err = "Larger than 10 MB"
            if err is None and len(added) >= MAX_UPLOAD_IMAGES:
                issues.append({"file": name, "problem": f"Limit of {MAX_UPLOAD_IMAGES} images per upload reached"})
                return added, issues
            if err:
                issues.append({"file": name, "problem": err})
                continue
            try:
                label = default_label if default_label != UNLABELLED else (folder_label or UNLABELLED)
                key = add_record(ds, make_record(name, blob, label, "uploaded"))
                if key:
                    added.append(key)
                else:
                    issues.append({"file": name, "problem": "Duplicate of an existing image, skipped"})
            except ValueError as e:
                issues.append({"file": name, "problem": str(e)})
    return added, issues


def assign_splits(ds: dict, train=0.7, val=0.15, seed=42):
    """Stratified split. Images are already unique, so no image can sit in two sets."""
    groups: dict[str, list] = {}
    for key, rec in sorted(ds.items()):
        rec["split"] = ""
        if rec["label"] != UNLABELLED:
            groups.setdefault(rec["label"], []).append(key)
    rng = random.Random(seed)
    for label in sorted(groups):
        keys = groups[label]
        rng.shuffle(keys)
        n = len(keys)
        test = 1 - train - val
        n_val = max(1, round(n * val)) if n >= 3 else 0
        n_test = max(1, round(n * test)) if n >= 3 else 0
        for i, k in enumerate(keys):
            ds[k]["split"] = "val" if i < n_val else "test" if i < n_val + n_test else "train"


def set_label(ds: dict, key: str, label: str):
    """Change a label. A newly labelled image goes to training until the next re-split."""
    rec = ds[key]
    rec["label"] = label
    if label == UNLABELLED:
        rec["split"] = ""
    elif not rec["split"]:
        rec["split"] = "train"


def classes_of(ds: dict) -> list[str]:
    found = {r["label"] for r in ds.values()} - {UNLABELLED}
    known = [c for c in ("normal", "scratch", "pitting", "rough") if c in found]
    return known + sorted(found - set(known))


def signature(ds: dict) -> str:
    """Fingerprint of images, labels and splits; tells whether a model is out of date."""
    text = "|".join(f"{k}:{r['label']}:{r['split']}" for k, r in sorted(ds.items()) if r["split"])
    return hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()[:10]


def to_frame(ds: dict) -> pd.DataFrame:
    cols = ["name", "label", "split", "origin", "width", "height"]
    df = pd.DataFrame([{"id": k, **{c: r[c] for c in cols}} for k, r in ds.items()], columns=["id"] + cols)
    return df


def split_items(ds: dict, split: str):
    return [(k, r) for k, r in sorted(ds.items()) if r["split"] == split]


def export_zip(ds: dict) -> bytes:
    """ZIP with one folder per label plus labels.csv; can be uploaded again later."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        rows = io.StringIO()
        w = csv.writer(rows)
        w.writerow(["id", "filename", "label", "split", "origin"])
        for k, r in ds.items():
            safe = re.sub(r"[^\w.\-]+", "_", r["name"])
            z.writestr(f"{r['label']}/{k}_{safe}", r["data"])
            w.writerow([k, r["name"], r["label"], r["split"], r["origin"]])
        z.writestr("labels.csv", rows.getvalue())
    return buf.getvalue()
