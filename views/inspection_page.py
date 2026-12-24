import streamlit as st

from core import dataset, inspection
from core import processing as ip
from core.inspection import Rules
from views import ui

s = st.session_state
ui.header("Live inspection", "One image in, one decision out. The rules decide what happens with the model's answer.")

left, right = st.columns([1, 1.6], gap="large")
with left:
    model = ui.model_picker("insp_model")
    if model is None:
        st.stop()
    where = st.segmented_control("Image source", ["Upload", "New demo images", "Dataset"], default="New demo images", required=True)
    data = name = None
    actual = ""
    if where == "Upload":
        up = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"])
        if up:
            data, name = up.getvalue(), up.name
    elif where == "Dataset":
        _, rec = ui.image_choice("insp_img", "pitting")
        if rec:
            data, name = rec["data"], rec["name"]
            actual = "" if rec["label"] == dataset.UNLABELLED else rec["label"]
            if rec["split"] in ("train", "val"):
                st.caption("This image was used to build the model, so a correct answer proves little. Test images are listed first.")
    else:
        files = sorted(dataset.DEMO_DIR.glob("*.jpg"))
        if files:
            f = st.selectbox("Demo image (never used in training)", files, format_func=lambda p: p.stem.replace("synthetic_demo_", "").replace("_", " "))
            data, name = f.read_bytes(), f.name
            actual = f.stem.split("_")[2]
        else:
            st.info("The demo images are missing. Use Upload or Dataset instead.")
    run = st.button("Inspect", type="primary", width="stretch", disabled=data is None)

    with st.expander("Inspection rules"):
        r = s.rules
        with st.form("rules"):
            labels = ui.all_labels()
            rej = st.multiselect("Categories to reject", labels, [x for x in r.reject_labels if x in labels], format_func=dataset.pretty)
            thr = st.slider("Reject when defect probability reaches", 0.05, 0.95, r.reject_threshold, 0.05,
                            help="Lower catches more defects but rejects more good parts.")
            unsure = st.toggle("Reject when the model is unsure", r.fail_when_unsure)
            conf = st.slider("Minimum confidence for a PASS", 0.30, 0.95, r.min_confidence, 0.05)
            use_area = st.toggle("Also limit the marked area", r.use_area_limit)
            area = st.slider("Largest marked area (%)", 0.1, 20.0, r.max_area_pct, 0.1)
            bright = st.slider("Accepted image brightness", 0, 255, (r.min_brightness, r.max_brightness),
                               help="Catches a failed light or an over-exposed camera.")
            sens = st.slider("Marking threshold (lower marks more)", 3.0, 12.0, r.sensitivity, 0.5)
            if st.form_submit_button("Apply rules"):
                s.rules = Rules(rej, thr, conf, unsure, use_area, area, *bright, sens)
                st.toast("Rules applied. They are also used by the PLC simulation.")

if run:
    try:
        gray = ip.decode(data)
        res = inspection.inspect(gray, model, s.rules)
        s.last = {"name": name, "data": data, "res": res, "actual": actual, "heat": model.attention(gray, res.label)}
        ui.add_history(inspection.history_row(res, name, "Live inspection", actual))
    except ValueError as e:
        s.last = None
        st.error(f"This file cannot be inspected: {e}")

with right:
    last = s.get("last")
    if not last:
        st.info("Choose an image and press Inspect.")
        st.stop()
    res = last["res"]
    ui.verdict(res.decision, res.reason)
    if last["name"] != name:
        st.caption(f"Result for {last['name']}. Press Inspect for the image selected now.")
    a, b, c = st.columns(3)
    a.metric("Category", dataset.pretty(res.label))
    b.metric("Confidence", f"{res.confidence:.0%}")
    c.metric("Inspection time", f"{res.milliseconds:.0f} ms", help="Classification and marking on this server.")
    a, b = st.columns(2)
    a.image(ui.safe_image(last["data"]), caption="Original", width="stretch")
    b.image(res.overlay, caption="Processed: " + res.overlay_note, width="stretch")
    if last["actual"]:
        ok = last["actual"] == res.label
        st.write(f"True category: **{dataset.pretty(last['actual'])}**. The model was **{'right' if ok else 'wrong'}**.")

if s.get("last"):
    import pandas as pd
    st.header("How sure is the model?")
    a, b = st.columns([1.3, 1], gap="large")
    probs = pd.DataFrame({"Category": [dataset.pretty(k) for k in res.probabilities], "Probability": list(res.probabilities.values())})
    with a:
        ui.hbar(probs, "Category", "Probability", fmt=".0%", limit=1.1)
        st.caption(f"Probability of any reject category: {res.defect_probability:.0%}. Marked area: {res.area_pct:.1f}%. Brightness: {res.brightness:.0f}.")
    with b:
        if s.last["heat"] is not None:
            st.image(ip.heat_overlay(ip.decode(s.last["data"]), s.last["heat"]), width="stretch",
                     caption="Grad-CAM: bright areas influenced the CNN most")
        else:
            st.caption("Marking comes from OpenCV background subtraction, separate from the classifier. It shows where the surface differs "
                       "from its surroundings. With the Small CNN, a Grad-CAM heat map appears here as well.")
