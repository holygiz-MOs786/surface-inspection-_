"""AI-Based Industrial Surface Defect Inspection & PLC-Controlled Rejection System."""
import streamlit as st

st.set_page_config(page_title="Surface Inspection Cell", page_icon=":material/precision_manufacturing:", layout="wide")

from views import ui  # noqa: E402

ui.style()
ui.init_state()

PAGES = {
    "home": ("views/home.py", "System overview", "factory"),
    "dataset": ("views/dataset_page.py", "Dataset management", "photo_library"),
    "labelling": ("views/labelling.py", "Image labelling", "label"),
    "processing": ("views/processing_page.py", "Image processing", "tune"),
    "training": ("views/training.py", "Model training", "model_training"),
    "inspection": ("views/inspection_page.py", "Live inspection", "center_focus_strong"),
    "plc": ("views/plc_page.py", "PLC & actuator simulation", "conveyor_belt"),
    "history": ("views/history.py", "History & reports", "monitoring"),
}
pages = {k: st.Page(path, title=title, icon=f":material/{icon}:", default=(k == "home"))
         for k, (path, title, icon) in PAGES.items()}
ui.PAGES.update(pages)

nav = st.navigation({"Start": [pages["home"]],
                     "Prepare": [pages[k] for k in ("dataset", "labelling", "processing", "training")],
                     "Run": [pages[k] for k in ("inspection", "plc", "history")]})
with st.sidebar:
    ui.sidebar_status()
nav.run()
