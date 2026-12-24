"""Shared session state, styling and small display helpers."""
from __future__ import annotations

import base64
import html

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import dataset, models
from core import processing as ip
from core.inspection import Rules
from core.plc import LinePLC

PAGES: dict = {}
BLUE, ORANGE, GREEN, RED, INK, MUTED = "#257de0", "#f47230", "#1E7B45", "#B3261E", "#1B2329", "#5A6670"
DEFAULT_MODEL = "Random Forest"
HISTORY_LIMIT = 5000

CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1280px;}
h1 {font-size: 1.85rem !important; font-weight: 650 !important; padding-bottom: .2rem !important;}
h2 {font-size: 1.25rem !important; font-weight: 620 !important;}
h3 {font-size: 1.05rem !important; font-weight: 620 !important;}
.lead {color: #46525B; max-width: 72ch; margin: 0 0 1rem;}
.verdict {border-radius: 4px; padding: .9rem 1.1rem; color: #fff; margin-bottom: .6rem;}
.verdict b {display: block; font-size: 2rem; line-height: 1.1;}
.verdict.pass {background: #1E7B45;} .verdict.fail {background: #B3261E;} .verdict.idle {background: #5A6670;}
.flow {display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: .4rem 0 1.2rem;}
.flow div {background: #fff; border: 1px solid #CDD3D8; border-radius: 4px; padding: .65rem .75rem; font-size: .86rem; color: #46525B;}
.flow b {display: block; color: #1B2329; font-size: .95rem; margin-bottom: .15rem;}
.flow span {color: #1F4E6B; font-weight: 650; font-variant-numeric: tabular-nums; margin-right: .35rem;}
.io {width: 100%; border-collapse: collapse; font-size: .86rem;}
.io td {padding: .28rem .4rem; border-bottom: 1px solid #DDE2E6;}
.io td:first-child {font-family: monospace; color: #46525B;}
.io td:last-child {text-align: right; font-weight: 650; white-space: nowrap;}
.io .on {color: #1E7B45;} .io .off {color: #5A6670; font-weight: 400;}
[data-testid="stMetricValue"] {font-size: 1.4rem;}
@media (max-width: 900px) {.flow {grid-template-columns: repeat(2, 1fr);}}
.st-key-estop button {background: #B3261E !important; border-color: #B3261E !important; color: #fff !important; font-weight: 650;}
.log {height: 390px; overflow-y: auto; background: #fff; border: 1px solid #CDD3D8; border-radius: 4px; font-size: .84rem;}
.log div {display: grid; grid-template-columns: 3.2rem 1fr; padding: .3rem .5rem; border-bottom: 1px solid #E3E7EA;}
.log span {color: #5A6670; font-variant-numeric: tabular-nums;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #CDD3D8; border-radius: 4px; padding: .6rem .8rem;}
</style>
"""


def style():
    st.html(CSS)


@st.cache_data(show_spinner="Loading the sample dataset")
def _sample():
    return dataset.load_sample()


@st.cache_resource(show_spinner="First start: training the Random Forest on the sample images (a few seconds)")
def _default_model(signature: str):
    """Trained live from the bundled images, once per server start. Nothing is pre-baked."""
    ds, _ = dataset.load_sample()
    return models.train(ds, DEFAULT_MODEL)


def init_state():
    s = st.session_state
    if "ds" not in s:
        reset_dataset()
    if "models" not in s:
        s.models, s.active = {}, None
        if s.ds:
            try:
                s.models[DEFAULT_MODEL] = _default_model(dataset.signature(s.ds))
                s.active = DEFAULT_MODEL
            except Exception as e:
                st.warning(f"The starter model could not be trained: {e}")
    s.setdefault("rules", Rules())
    s.setdefault("history", [])
    s.setdefault("history_dropped", 0)
    s.setdefault("extra_labels", [])
    if "plc" not in s:
        s.plc = LinePLC()


def reset_dataset():
    st.session_state.ds, st.session_state.ds_issues = _sample()


def active_model():
    s = st.session_state
    return s.models.get(s.active)


def is_stale(model) -> bool:
    return model.signature != dataset.signature(st.session_state.ds)


def all_labels() -> list[str]:
    labels = list(dict.fromkeys(["normal", "scratch", "pitting", "rough",
                                 *dataset.classes_of(st.session_state.ds), *st.session_state.extra_labels]))
    return labels


def add_history(row: dict):
    h = st.session_state.history
    h.append(row)
    if len(h) > HISTORY_LIMIT:
        st.session_state.history_dropped += len(h) - HISTORY_LIMIT
        del h[:-HISTORY_LIMIT]


def header(title: str, lead: str):
    st.title(title)
    st.html(f'<p class="lead">{html.escape(lead)}</p>')


def flow(steps):
    cells = "".join(f"<div><b><span>{i}</span>{html.escape(t)}</b>{html.escape(d)}</div>"
                    for i, (t, d) in enumerate(steps, 1))
    st.html(f'<div class="flow">{cells}</div>')


def verdict(decision: str, text: str):
    kind = {"PASS": "pass", "FAIL": "fail"}.get(decision, "idle")
    st.html(f'<div class="verdict {kind}" role="status"><b>{html.escape(decision)}</b>{html.escape(text)}</div>')


def io_table(tags):
    rows = "".join(f'<tr><td>{t["address"]}</td><td>{html.escape(t["signal"])}</td>'
                   f'<td class="{"on" if t["state"] else "off"}">{"● ON" if t["state"] else "○ off"}</td></tr>' for t in tags)
    st.html(f'<table class="io">{rows}</table>')


def event_log(events):
    rows = "".join(f'<div><span>{e["time_s"]:.1f} s</span>{html.escape(e["event"])}</div>' for e in reversed(events))
    st.html(f'<div class="log" tabindex="0" aria-label="Event log">{rows}</div>')


def sidebar_status():
    s = st.session_state
    m = active_model()
    st.caption("SESSION")
    st.markdown(f"**{len(s.ds)}** images  \nModel: **{m.kind if m else 'none trained'}**")
    st.caption("Images are synthetic. The PLC and actuator are simulated in software; no hardware is connected.")


def model_picker(key: str):
    """Select the active model. Returns it, or None after showing what to do."""
    s = st.session_state
    if not s.models:
        st.info("No trained model yet. Train one on the Model training page first.")
        if "training" in PAGES:
            st.page_link(PAGES["training"])
        return None
    names = list(s.models)
    if s.active not in names:
        s.active = names[0]
    choice = st.selectbox("Model", names, index=names.index(s.active), key=key, help="Train more models on the Model training page.")
    if choice != s.active:
        s.active = choice
        st.rerun()  # refresh the model name in the sidebar
    model = s.models[s.active]
    if is_stale(model):
        st.warning("Labels, images or splits changed after this model was trained. Train it again to include them.")
    return model


@st.cache_data(max_entries=600, show_spinner=False)
def thumb_uri(data: bytes, size: int = 72) -> str:
    img = ip.resize(ip.decode(data), size)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()


# --- charts -----------------------------------------------------------------
def _finish(chart):
    return (chart.configure_view(strokeWidth=0)
            .configure_axis(gridColor="#E3E7EA", domainColor="#CDD3D8", tickColor="#CDD3D8", labelColor=MUTED,
                            titleColor=MUTED, titleFontWeight="normal", labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=INK, titleColor=MUTED, labelFontSize=12, orient="top")
            .properties(background="#FFFFFF", padding={"left": 12, "top": 12, "right": 16, "bottom": 12}))


def hbar(df: pd.DataFrame, cat: str, val: str, title: str = "", fmt=",.0f", height=None, limit=None):
    """Horizontal bars, one hue, value written at the end of each bar."""
    scale = alt.Scale(domain=[0, limit]) if limit else alt.Undefined
    base = alt.Chart(df).encode(
        y=alt.Y(f"{cat}:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
        x=alt.X(f"{val}:Q", title=title or None, scale=scale, axis=alt.Axis(tickCount=4, format=fmt)),
        tooltip=[alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{val}:Q", format=fmt)])
    bars = base.mark_bar(size=16, color=BLUE, cornerRadiusEnd=4)
    text = base.mark_text(align="left", dx=5, color=INK, fontSize=12).encode(text=alt.Text(f"{val}:Q", format=fmt))
    st.altair_chart(_finish((bars + text).properties(height=height or max(90, 30 * len(df) + 10))), width="stretch", theme=None)


def confusion(matrix, names):
    df = pd.DataFrame([{"Actual": a, "Predicted": p, "Images": matrix[i][j], "ok": i == j}
                       for i, a in enumerate(names) for j, p in enumerate(names)])
    top = max(1, int(df.Images.max()))
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=names, axis=alt.Axis(orient="top", labelAngle=0, ticks=False, domain=False)),
        y=alt.Y("Actual:N", sort=names, axis=alt.Axis(ticks=False, domain=False)),
        tooltip=["Actual", "Predicted", "Images"])
    cells = base.mark_rect(stroke="#fff", strokeWidth=2, cornerRadius=3).encode(
        color=alt.Color("Images:Q", scale=alt.Scale(domain=[0, top], range=["#EEF3F8", "#1b5fae"]), legend=None))
    text = base.mark_text(fontSize=15, fontWeight=600).encode(
        text="Images:Q", color=alt.condition(alt.datum.Images > top * 0.5, alt.value("#fff"), alt.value(INK)))
    st.altair_chart(_finish((cells + text).properties(height=max(200, 58 * len(names)))), width="stretch", theme=None)


def lines(df: pd.DataFrame, x: str, series: dict, ytitle: str, fmt=".2f"):
    long = df.melt(x, list(series), "Series", "Value").replace({"Series": series})
    names = list(series.values())
    enc = alt.Chart(long).encode(
        x=alt.X(f"{x}:Q", title=x.capitalize(), axis=alt.Axis(tickMinStep=1, grid=False)),
        y=alt.Y("Value:Q", title=ytitle, axis=alt.Axis(tickCount=5)),
        color=alt.Color("Series:N", sort=names, title=None, scale=alt.Scale(domain=names, range=[BLUE, ORANGE][:len(names)]),
                        legend=alt.Legend() if len(names) > 1 else None),
        tooltip=[alt.Tooltip(f"{x}:Q"), "Series:N", alt.Tooltip("Value:Q", format=fmt)])
    st.altair_chart(_finish((enc.mark_line(strokeWidth=2) + enc.mark_point(size=60, opacity=0)).properties(height=240)),
                    width="stretch", theme=None)


def csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV that Excel opens correctly. Text starting with a formula sign is made harmless."""
    def safe(v):
        return "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" else v
    return df.map(safe).to_csv(index=False).encode("utf-8-sig")


def image_choice(key: str, label_first: str = ""):
    """Pick a dataset image, test images first. Returns (id, record) or (None, None)."""
    ds = st.session_state.ds
    if not ds:
        st.info("The dataset is empty. Upload images on the Dataset management page.")
        return None, None
    ids = sorted(ds, key=lambda k: (ds[k]["split"] != "test", ds[k]["label"] != label_first, ds[k]["label"], ds[k]["name"]))
    k = st.selectbox("Dataset image", ids, key=key,
                     format_func=lambda i: f'{ds[i]["name"]}  ({dataset.pretty(ds[i]["label"])}, {ds[i]["split"] or "no split"})')
    return k, ds[k]


def safe_image(data: bytes):
    """Decoded RGB image or None with a message."""
    try:
        ip.decode(data)
        return ip.decode_colour(data)
    except ValueError as e:
        st.error(f"This file cannot be used: {e}")
        return None


def as_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
