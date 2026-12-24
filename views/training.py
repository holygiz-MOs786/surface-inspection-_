import pandas as pd
import streamlit as st

from core import dataset, models
from views import ui

s = st.session_state
ui.header("Model training", "Models learn from the training set, are tuned on validation and are scored once on test images they have never seen.")
if note := s.pop("train_note", None):
    st.success(note)

problems = models.check_ready(s.ds)
if problems:
    st.error("Training cannot start yet.")
    for p in problems:
        st.write("- " + p)
else:
    df = dataset.to_frame(s.ds)
    n = df.split.value_counts()
    st.write(f"Ready: **{n['train']}** training, **{n['val']}** validation and **{n['test']}** test images in {len(dataset.classes_of(s.ds))} categories.")

with st.form("train"):
    kinds = st.multiselect("Models to train", list(models.MODEL_TYPES), default=["HOG + SVM", "Random Forest"])
    epochs = st.slider("CNN epochs", 5, 40, 20, 5, help="Only used by the CNN. More epochs take longer.")
    st.caption("Usual time on a small server: HOG + SVM 1 to 3 s, Random Forest 4 to 10 s, Small CNN 30 to 120 s.")
    go = st.form_submit_button("Train", type="primary", disabled=bool(problems))
with st.expander("What each model does"):
    for k, v in models.MODEL_TYPES.items():
        st.write(f"**{k}.** {v}")
    st.write("Transfer learning is left out on purpose: PyTorch or TensorFlow would make the app slow to install and could exceed the memory of a free Streamlit server.")

if go and not kinds:
    st.error("Choose at least one model.")
elif go:
    for kind in kinds:
        bar = st.progress(0.0, f"{kind}: starting")
        try:
            s.models[kind] = models.train(s.ds, kind, epochs=epochs, progress=lambda f, t, k=kind: bar.progress(min(f, 1.0), f"{k}: {t}"))
            s.active = kind if s.active is None else s.active
        except Exception as e:
            st.error(f"{kind} could not be trained: {e}")
            st.stop()
    s.train_note = "Training finished: " + ", ".join(f"{k} in {s.models[k].seconds:.1f} s" for k in kinds)
    s.train_view = kinds[-1]
    st.rerun()

if not s.models:
    st.info("Results appear here after the first training run.")
    st.stop()

st.header("Model comparison")
rows = [{"Model": k, "Accuracy": m.metrics["accuracy"], "Precision": m.metrics["precision"], "Recall": m.metrics["recall"], "F1-score": m.metrics["f1"],
         "Defects missed": m.metrics.get("escape_rate"), "Good parts rejected": m.metrics.get("false_reject_rate"),
         "Validation accuracy": m.val_accuracy, "Training time (s)": round(m.seconds, 1),
         "Status": "Out of date, train again" if ui.is_stale(m) else "Current"} for k, m in s.models.items()]
pct = st.column_config.NumberColumn(format="%.1f %%")
SHARES = ("Accuracy", "Precision", "Recall", "F1-score", "F1", "Defects missed", "Good parts rejected", "Validation accuracy")


def percent(frame):
    """Shares as 0-100, so every column shows one decimal."""
    return frame.assign(**{c: frame[c].astype(float) * 100 for c in SHARES if c in frame})


st.dataframe(percent(pd.DataFrame(rows)), hide_index=True, width="stretch",
             column_config={c: pct for c in SHARES})
some = next(iter(s.models.values()))
n_test = some.counts["test"]
st.caption(f"Precision, recall and F1 are averages over the categories. The test set has only {n_test} images, so one image changes accuracy by "
           f"{1 / n_test:.1%}. Use the larger check below before comparing close results. "
           "Synthetic images are cleaner than a factory; real parts will score lower.")
if len(s.models) == 1:
    st.info("Only the starter model is trained so far. Train HOG + SVM or the Small CNN above to compare.")

names = list(s.models)
if s.get("train_view") not in names:
    s.train_view = names[0]
kind = st.segmented_control("Show details for", names, default=s.train_view, required=True)
s.train_view = kind
m = s.models[kind]
st.caption(f"Chosen on validation: {m.settings}. Trained on {m.counts['train']} images.")

a, b = st.columns([1.1, 1], gap="large")
with a:
    st.subheader("Confusion matrix (test images)")
    ui.confusion(m.metrics["confusion"], [dataset.pretty(c) for c in m.classes])
with b:
    st.subheader("Per category")
    st.dataframe(percent(pd.DataFrame(m.metrics["per_class"]).rename(columns=str.capitalize)), hide_index=True, width="stretch",
                 column_config={c: pct for c in ("Precision", "Recall", "F1")})
    if "escape_rate" in m.metrics:
        x, y = st.columns(2)
        x.metric("Defects missed", f"{m.metrics['escape_rate']:.0%}", help="Defective test parts called normal. The costly mistake in quality control.")
        y.metric("Good parts rejected", f"{m.metrics['false_reject_rate']:.0%}", help="Normal test parts called defective. Causes scrap and rework.")

if m.history:
    h = pd.DataFrame(m.history)
    a, b = st.columns(2)
    with a:
        st.subheader("Loss per epoch")
        ui.lines(h, "epoch", {"train_loss": "Training", "val_loss": "Validation"}, "Loss")
    with b:
        st.subheader("Validation accuracy per epoch")
        ui.lines(h, "epoch", {"val_accuracy": "Validation accuracy"}, "Accuracy", ".0%")
if kind == "Random Forest":
    from core import features
    from core.synthetic import generate
    st.subheader("What the forest looks at most")
    keys = list(features.texture_features(generate("normal", 1)[0]))
    imp = pd.DataFrame({"Feature": keys, "Importance": m.estimator.feature_importances_}).nlargest(8, "Importance")
    ui.hbar(imp, "Feature", "Importance", fmt=".1%")

st.header("Larger check on new images")
st.write("Draws 200 new synthetic images that are in no split and scores the selected model. Same generator, so it tests stability, not real-world performance.")
s.setdefault("fresh", {})
if st.button(f"Check {kind} on 200 new images"):
    bar = st.progress(0.0, "Starting")
    try:
        s.fresh[kind] = (id(m), models.fresh_check(m, progress=lambda f, t: bar.progress(f, t)))
        bar.empty()
    except ValueError as e:
        bar.empty()
        st.error(str(e))
if kind in s.fresh and s.fresh[kind][0] == id(m):
    r = s.fresh[kind][1]
    for col, (t, v) in zip(st.columns(4), [("Accuracy", r["accuracy"]), ("F1-score", r["f1"]), ("Defects missed", r["escape_rate"]),
                                           ("Good parts rejected", r["false_reject_rate"])]):
        col.metric(t, f"{v:.1%}")
