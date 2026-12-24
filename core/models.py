"""Training, honest evaluation and prediction for the three model types."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import cnn, dataset, features
from . import processing as ip

MODEL_TYPES = {
    "HOG + SVM": "Baseline. Gradient-direction histograms and an RBF support vector machine.",
    "Random Forest": "35 named texture and surface measurements and a forest of decision trees.",
    "Small CNN": "Three convolution layers trained from scratch, written in NumPy.",
}
EXTRACT = {"HOG + SVM": features.hog, "Random Forest": features.texture_vector, "Small CNN": cnn.prepare}


@dataclass
class TrainedModel:
    kind: str
    classes: list
    estimator: object
    signature: str
    metrics: dict = field(default_factory=dict)
    val_accuracy: float = 0.0
    settings: str = ""
    seconds: float = 0.0
    counts: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    trained_on: str = ""

    def predict_proba(self, images) -> np.ndarray:
        X = np.stack([EXTRACT[self.kind](i) for i in images])
        return self.estimator.predict_proba(X)

    def predict(self, img):
        p = self.predict_proba([img])[0]
        return self.classes[int(p.argmax())], {c: float(v) for c, v in zip(self.classes, p)}

    def attention(self, img, label):
        """Grad-CAM heat map for the CNN, None for the other models."""
        if self.kind != "Small CNN":
            return None
        return self.estimator.grad_cam(cnn.prepare(img), self.classes.index(label))


def check_ready(ds) -> list[str]:
    """Return the reasons why training cannot start (empty list = ready)."""
    problems = []
    classes = dataset.classes_of(ds)
    if len(classes) < 2:
        return ["At least two labelled categories are needed."]
    for c in classes:
        n = {s: sum(r["label"] == c and r["split"] == s for r in ds.values()) for s in dataset.SPLITS}
        if n["train"] < 4 or n["val"] < 1 or n["test"] < 1:
            problems.append(f"{dataset.pretty(c)}: needs at least 4 training, 1 validation and 1 test image "
                            f"(now {n['train']} / {n['val']} / {n['test']}).")
    return problems


def _load(ds, split, classes, extract):
    items = dataset.split_items(ds, split)
    X = np.stack([extract(ip.decode(r["data"])) for _, r in items])
    return X, np.array([classes.index(r["label"]) for _, r in items])


def _fit_svm(X, y, Xv, yv, seed, say):
    folds = min(5, int(np.bincount(y).min()))
    best = None
    for c in (1, 5, 20):
        say(0.4, f"Trying C = {c}")
        m = CalibratedClassifierCV(make_pipeline(StandardScaler(), SVC(C=c, gamma="scale")), cv=folds, ensemble=False)
        m.fit(X, y)
        score = m.score(Xv, yv)
        if best is None or score > best[0]:
            best = (score, m, f"C = {c}")
    return best


def _fit_rf(X, y, Xv, yv, seed, say):
    best = None
    for leaf in (1, 3):
        say(0.4, f"Trying minimum leaf size {leaf}")
        m = RandomForestClassifier(200, min_samples_leaf=leaf, class_weight="balanced", random_state=seed, n_jobs=1)
        m.fit(X, y)
        score = m.score(Xv, yv)
        if best is None or score > best[0]:
            best = (score, m, f"200 trees, minimum leaf {leaf}")
    return best


def train(ds, kind, seed=42, epochs=20, progress=None) -> TrainedModel:
    """Fit on train, choose settings on validation, score once on the untouched test set."""
    say = progress or (lambda frac, text: None)
    problems = check_ready(ds)
    if problems:
        raise ValueError(" ".join(problems))
    t0 = time.perf_counter()
    classes = dataset.classes_of(ds)
    extract = EXTRACT[kind]
    say(0.05, "Extracting features from training images")
    X, y = _load(ds, "train", classes, extract)
    say(0.25, "Extracting features from validation images")
    Xv, yv = _load(ds, "val", classes, extract)

    history = []
    if kind == "Small CNN":
        net = cnn.SmallCNN(len(classes), seed)
        history = net.fit(X, y, Xv, yv, epochs=epochs, seed=seed, on_epoch=lambda h, n: say(
            0.25 + 0.65 * h["epoch"] / n, f"Epoch {h['epoch']}/{n}: validation accuracy {h['val_accuracy']:.0%}"))
        val_acc = float((net.predict_proba(Xv).argmax(1) == yv).mean())
        best_epoch = min(history, key=lambda h: h["val_loss"])["epoch"]
        est, settings = net, f"{epochs} epochs, best epoch {best_epoch}"
    else:
        val_acc, est, settings = (_fit_svm if kind == "HOG + SVM" else _fit_rf)(X, y, Xv, yv, seed, say)

    say(0.92, "Scoring the untouched test set")
    Xt, yt = _load(ds, "test", classes, extract)
    model = TrainedModel(kind, classes, est, dataset.signature(ds), evaluate(yt, est.predict_proba(Xt).argmax(1), classes),
                         float(val_acc), settings, time.perf_counter() - t0,
                         {"train": len(y), "val": len(yv), "test": len(yt)}, history,
                         "synthetic" if all(r["origin"] == "synthetic" for r in ds.values() if r["split"]) else "mixed")
    if kind == "Small CNN":
        est._release()
    say(1.0, "Done")
    return model


def evaluate(y_true, y_pred, classes) -> dict:
    idx = list(range(len(classes)))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=idx, average="macro", zero_division=0)
    cp, cr, cf, n = precision_recall_fscore_support(y_true, y_pred, labels=idx, average=None, zero_division=0)
    out = {"accuracy": float(accuracy_score(y_true, y_pred)), "precision": float(p), "recall": float(r), "f1": float(f),
           "confusion": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
           "per_class": [{"category": dataset.pretty(c), "precision": float(cp[i]), "recall": float(cr[i]),
                          "f1": float(cf[i]), "test images": int(n[i])} for i, c in enumerate(classes)]}
    if "normal" in classes:
        k = classes.index("normal")
        bad, good = np.asarray(y_true) != k, np.asarray(y_true) == k
        pred_good = np.asarray(y_pred) == k
        out["escape_rate"] = float((bad & pred_good).sum() / max(1, bad.sum()))      # defect passed
        out["false_reject_rate"] = float((good & ~pred_good).sum() / max(1, good.sum()))  # good part rejected
    return out


def fresh_check(model, per_class=50, seed=50000, progress=None) -> dict:
    """Score a model on newly drawn synthetic images that are in no dataset split."""
    from . import synthetic
    if not set(synthetic.CLASSES) <= set(model.classes):
        raise ValueError("The model needs the four built-in categories for this check.")
    y, p = [], []
    for n, label in enumerate(synthetic.CLASSES):
        for start in range(0, per_class, 25):
            count = min(25, per_class - start)
            batch = [synthetic.generate(label, seed + start + i)[0] for i in range(count)]
            p += list(model.predict_proba(batch).argmax(1))
            y += [model.classes.index(label)] * count
            if progress:
                progress((n * per_class + start + count) / (4 * per_class), f"{len(y)} images checked")
    return evaluate(y, p, model.classes)
