import math

import pandas as pd
import streamlit as st

from core import dataset
from views import ui

s = st.session_state
ui.header("Dataset management", "View, add, check and split the images. Changes live in this browser session; export them to keep them.")
if note := s.pop("ds_note", None):
    st.success(note)

df = dataset.to_frame(s.ds)
labelled = df[df.label != dataset.UNLABELLED]
c = st.columns(5)
for col, (name, val) in zip(c, [("Images", len(df)), ("Training", (df.split == "train").sum()), ("Validation", (df.split == "val").sum()),
                                ("Test", (df.split == "test").sum()), ("Unlabelled", len(df) - len(labelled))]):
    col.metric(name, int(val))

browse, add, split, check = st.tabs(["Browse", "Add images", "Split and statistics", "Integrity and export"])

with browse:
    if df.empty:
        st.info("The dataset is empty. Add images, or restore the sample dataset under Integrity and export.")
    else:
        f = st.columns([2, 2, 2, 1])
        labels = f[0].multiselect("Category", sorted(df.label.unique()), format_func=dataset.pretty, placeholder="All")
        splits = f[1].multiselect("Split", ["train", "val", "test"], placeholder="All")
        origins = f[2].multiselect("Origin", sorted(df.origin.unique()), placeholder="All")
        # Mix the categories, so that the first page shows every kind of surface.
        view = df.assign(n=df.groupby("label").cumcount()).sort_values(["n", "label"])
        for col, chosen in (("label", labels), ("split", splits), ("origin", origins)):
            if chosen:
                view = view[view[col].isin(chosen)]
        pages = max(1, math.ceil(len(view) / 18))
        page = f[3].number_input("Page", 1, pages, min(pages, 1), help=f"{pages} pages")
        st.caption(f"{len(view)} images, page {page} of {pages}. {(view.origin == 'synthetic').sum()} are synthetic, {(view.origin == 'uploaded').sum()} uploaded.")
        rows = view.iloc[(page - 1) * 18: page * 18]
        for start in range(0, len(rows), 6):
            for col, r in zip(st.columns(6), rows.iloc[start:start + 6].itertuples()):
                col.image(s.ds[r.id]["data"], width="stretch",
                          caption=f'{dataset.pretty(r.label)} ({r.split or "no split"})')
        if len(view):
            st.subheader("Preview")
            pick = st.selectbox("Image", list(view.id), format_func=lambda i: s.ds[i]["name"])
            a, b = st.columns([1, 1])
            a.image(s.ds[pick]["data"], width="stretch")
            rec = s.ds[pick]
            b.table(pd.DataFrame({"Value": {"File": rec["name"], "Category": dataset.pretty(rec["label"]), "Split": rec["split"] or "none",
                                            "Origin": rec["origin"], "Size": f'{rec["width"]} x {rec["height"]} px', "Image id": pick}}))

with add:
    st.write("Upload single images or a ZIP. In a ZIP, folder names become categories, for example `scratch/part1.jpg`.")
    label = st.selectbox("Category for this upload", [dataset.UNLABELLED] + ui.all_labels(), format_func=lambda x:
                         "Use ZIP folder names, otherwise unlabelled" if x == dataset.UNLABELLED else dataset.pretty(x))
    s.setdefault("upload_round", 0)
    files = st.file_uploader("Images or ZIP", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff", "zip"],
                             accept_multiple_files=True, key=f"up{s.upload_round}")
    if st.button("Add to dataset", type="primary", disabled=not files):
        added, issues = dataset.import_files(s.ds, [(x.name, x.getvalue()) for x in files], label)
        for k in added:  # new labelled images train only, so the test set stays untouched
            dataset.set_label(s.ds, k, s.ds[k]["label"])
        s.last_import = issues
        s.ds_note = f"Added: {len(added)}. Skipped: {len(issues)}. Labelled ones went to the training set; split again to spread them."
        s.upload_round += 1
        st.rerun()
    if s.get("last_import"):
        st.write("Skipped in the last upload")
        st.dataframe(pd.DataFrame(s.last_import), hide_index=True, width="stretch")

with split:
    st.write("The split happens before training and keeps the category mix equal. Identical images are removed on import, so none can sit in two sets.")
    with st.form("split"):
        a, b, d = st.columns(3)
        tr = a.slider("Training %", 50, 80, 70, 5)
        va = b.slider("Validation %", 10, 25, 15, 5, help="The rest becomes the test set (at least 5 %).")
        seed = d.number_input("Random seed", 0, 9999, 42, help="The same seed always gives the same split.")
        if st.form_submit_button("Split the dataset", type="primary"):
            if tr + va > 95:
                st.error("Leave at least 5 % for testing.")
            else:
                dataset.assign_splits(s.ds, tr / 100, va / 100, int(seed))
                s.ds_note = f"Split into {tr} / {va} / {100 - tr - va} %. Train the models again to use it."
                st.rerun()
    if len(labelled):
        order = dataset.classes_of(s.ds)
        table = pd.crosstab(labelled.label, labelled.split).reindex(index=order, columns=["train", "val", "test"], fill_value=0)
        table["total"] = table.sum(axis=1)
        table.index = [dataset.pretty(x) for x in table.index]
        a, b = st.columns(2)
        with a:
            st.subheader("Images per category")
            ui.hbar(table.reset_index(names="Category"), "Category", "total")
        with b:
            st.subheader("Split per category")
            st.dataframe(table.rename(columns={"train": "Training", "val": "Validation", "test": "Test", "total": "Total"}), width="stretch")
            big, small = table["total"].max(), table["total"].min()
            st.caption("The categories are balanced." if big <= 1.5 * small else
                       f"The largest category has {big / max(small, 1):.1f} times the images of the smallest. Add images to even this out.")

with check:
    st.subheader("Integrity")
    if s.ds_issues:
        st.warning(f"{len(s.ds_issues)} problems found while loading the sample dataset.")
        st.dataframe(pd.DataFrame(s.ds_issues), hide_index=True, width="stretch")
    else:
        st.success("Every image listed in the manifest was found, is readable and is unique.")
    st.write("See how bad files are handled: this tries to add an empty file, a damaged image and a duplicate.")
    if st.button("Run the bad-file test"):
        dup = next(iter(s.ds.values()))["data"] if s.ds else b""
        added, issues = dataset.import_files(s.ds, [("empty.jpg", b""), ("damaged.jpg", b"\xff\xd8 this is not an image"), ("duplicate.jpg", dup)])
        st.dataframe(pd.DataFrame(issues), hide_index=True, width="stretch")
        st.caption(f"{len(added)} added, {len(issues)} skipped with a reason. The app keeps running.")
    st.subheader("Keep or restore")
    a, b, d = st.columns(3)
    if s.ds:
        if a.button("Prepare dataset ZIP", width="stretch"):
            s.export = dataset.export_zip(s.ds)
        if s.get("export"):
            a.download_button("Download dataset ZIP", s.export, "dataset_export.zip", "application/zip", width="stretch")
        b.download_button("Download label list (CSV)", ui.csv_bytes(df), "labels.csv", "text/csv", width="stretch")
    if d.button("Restore the sample dataset", width="stretch", help="Removes uploads and label changes from this session."):
        ui.reset_dataset()
        s.pop("export", None)
        s.ds_note = "Sample dataset restored."
        st.rerun()
