import pandas as pd
import streamlit as st

from core import features
from core import processing as ip
from views import ui

ui.header("Image processing", "Each step prepares the image so that a defect becomes something that can be measured.")

src, controls = st.columns([1, 1], gap="large")
with src:
    where = st.segmented_control("Image source", ["Dataset", "Upload"], default="Dataset", required=True)
    if where == "Upload":
        up = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"])
        data = up.getvalue() if up else None
    else:
        _, rec = ui.image_choice("proc_img", "scratch")
        data = rec["data"] if rec else None
if not data:
    st.info("Choose an image to start.")
    st.stop()
rgb = ui.safe_image(data)
if rgb is None:
    st.stop()

with controls:
    size = st.select_slider("Resize to (px)", [128, 256, 384, 512], 256)
    kernel = st.slider("Gaussian blur kernel", 1, 15, 5, 2, help="Removes sensor noise. Too much also removes fine scratches.")

p1, p2, p3 = st.columns(3)
with p1:
    method = st.selectbox("Threshold method", ["Adaptive", "Otsu", "Fixed"], help="Adaptive copes with uneven lighting; Otsu picks one global level.")
    invert = st.toggle("Defect is darker than the surface", False)
    value = st.slider("Fixed threshold level", 0, 255, 127, disabled=method != "Fixed")
    c_val = st.slider("Adaptive offset", 0, 30, 12, disabled=method != "Adaptive", help="How far a pixel must differ from its neighbourhood.")
with p2:
    low, high = st.slider("Canny thresholds", 0, 300, (40, 110))
    source = st.selectbox("Find contours in", ["Threshold image", "Canny edges", "Background subtraction"], index=2,
                          help="Background subtraction is what Live Inspection uses to mark defects.")
with p3:
    op = st.selectbox("Morphological operation", list(ip.MORPH), index=3)
    mk = st.slider("Morphology kernel", 3, 21, 5, 2)
    min_area = st.slider("Smallest contour area (px)", 0, 500, 30, 10)

resized = ip.resize(rgb, size)
gray = ui.as_gray(resized)
smooth = ip.blur(gray, kernel)
binary = ip.threshold(smooth, method, value, 31, c_val if invert else -c_val, invert)
edges = ip.canny(smooth, low, high)
base = {"Threshold image": binary, "Canny edges": edges, "Background subtraction": ip.localise(gray)[1]}[source]
morph = ip.morphology(base, op, mk)
contours = ip.find_contours(morph, min_area)
result = ip.draw_contours(gray, contours, boxes=True)

st.header("Original and result")
a, b = st.columns(2)
a.image(rgb, caption=f"Original, {rgb.shape[1]} x {rgb.shape[0]} px", width="stretch")
b.image(result, caption=f"{len(contours)} contours marked", width="stretch")

st.header("Every step")
steps = [("1 Resized", resized), ("2 Grayscale", gray), ("3 Gaussian blur", smooth), (f"4 Threshold ({method})", binary),
         ("5 Canny edges", edges), (f"6 Morphology: {op}", morph)]
for start in (0, 3):
    for col, (name, img) in zip(st.columns(3), steps[start:start + 3]):
        col.image(img, caption=name, width="stretch")
st.caption("The bundled images are already grey, so steps 1 and 2 look the same. Upload a colour photo to see the conversion.")

if contours:
    rows = [ip.measure(c) for c in contours]
    st.header("Contour measurements")
    st.dataframe(pd.DataFrame(rows).sort_values("area_px", ascending=False), hide_index=True, width="stretch")

st.header("Texture and surface features")
st.write("The Random Forest uses these numbers instead of raw pixels.")
f = features.texture_features(gray)
names = {"contrast_std": "Contrast (standard deviation)", "laplacian_variance": "Sharpness (Laplacian variance)", "edge_density": "Edge density",
         "local_std_mean": "Local roughness", "glcm_homogeneity_h": "GLCM homogeneity", "glcm_contrast_h": "GLCM contrast",
         "defect_regions": "Regions unlike the background", "defect_area_pct": "Marked area %"}
cols = st.columns(4)
for i, (k, n) in enumerate(names.items()):
    cols[i % 4].metric(n, f"{f[k]:.3g}")
with st.expander(f"All {len(f)} features"):
    st.dataframe(pd.DataFrame({"feature": list(f), "value": list(f.values())}), hide_index=True, width="stretch")
