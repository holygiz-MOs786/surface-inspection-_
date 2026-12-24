import streamlit as st

from core import dataset
from views import ui

s = st.session_state
ui.header("Surface defect inspection and rejection cell",
          "A camera image of a metal surface is processed, classified and turned into a PASS or FAIL. "
          "A simulated PLC then lets the part continue or fires a pneumatic cylinder to reject it.")

model = ui.active_model()
c = st.columns(4)
c[0].metric("Images in the dataset", len(s.ds))
c[1].metric("Categories", len(dataset.classes_of(s.ds)))
c[2].metric("Active model", model.kind if model else "None")
right_n = round(model.metrics["accuracy"] * model.counts["test"]) if model else 0
c[3].metric("Test images correct", f"{right_n} of {model.counts['test']}" if model else "n/a",
            help="Images the model never saw in training. They are synthetic and few, so expect lower values on real parts. "
                 "The Model training page has a larger check.")

st.header("From image to actuator")
ui.flow([
    ("Collect images", "240 synthetic metal surfaces are built in. Add your own at any time."),
    ("Label", "Each image gets one category: normal, scratch, dents / pitting or rough."),
    ("Split", "Training, validation and test sets are fixed before any model is trained."),
    ("Process", "OpenCV: blur, threshold, edges, contours, morphology, texture."),
    ("Train", "HOG + SVM baseline, Random Forest and a small CNN."),
    ("Inspect", "Category, confidence and defect location for a new image."),
    ("Decide", "Configurable rules turn probabilities into PASS or FAIL."),
    ("Reject", "The simulated PLC tracks the part and fires the cylinder."),
])

left, right = st.columns(2, gap="large")
with left:
    st.header("Show it in one minute")
    st.page_link(ui.PAGES["dataset"], label="1. Dataset: the images and the split")
    st.page_link(ui.PAGES["processing"], label="2. Processing: how a defect becomes measurable")
    st.page_link(ui.PAGES["training"], label="3. Training: real metrics and the confusion matrix")
    st.page_link(ui.PAGES["inspection"], label="4. Inspection: one image, one decision")
    st.page_link(ui.PAGES["plc"], label="5. PLC: start the line and watch a reject")
with right:
    st.header("What is real and what is simulated")
    st.markdown(
        "- **Real:** image processing, model training, metrics, predictions, inspection rules and PLC logic all run live.\n"
        "- **Synthetic:** the bundled images are drawn by code. They are not real inspection data.\n"
        "- **Simulated:** conveyor, sensor, camera trigger, PLC and cylinder are software. No hardware is connected.\n"
        "- **Prepared, not used:** a Modbus TCP template shows where a real PLC would connect."
    )
