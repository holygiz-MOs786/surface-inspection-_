import streamlit as st

from core import dataset
from views import ui

s = st.session_state
ds = s.ds
ui.header("Image labelling", "Labels are what the model learns from. Check one image at a time, or edit many in the table.")
if note := s.pop("lab_note", None):
    st.success(note)
if not ds:
    st.info("The dataset is empty. Add images on the Dataset management page.")
    st.stop()

labels = ui.all_labels()
one, many, cats = st.tabs(["One by one", "Table", "Categories"])

with one:
    options = ["All"] + [x for x in [dataset.UNLABELLED] + labels if any(r["label"] == x for r in ds.values())]
    show = st.selectbox("Show", options, format_func=lambda x: x if x == "All" else dataset.pretty(x))
    ids = [k for k, r in sorted(ds.items(), key=lambda kv: (kv[1]["label"], kv[1]["name"])) if show in ("All", r["label"])]
    s.lab_pos = min(s.get("lab_pos", 0), len(ids) - 1)
    key = ids[s.lab_pos]
    rec = ds[key]
    a, b = st.columns([1, 1], gap="large")
    a.image(rec["data"], width="stretch")
    with b:
        st.write(f"**{rec['name']}**")
        st.write(f"Image {s.lab_pos + 1} of {len(ids)}. Current category: **{dataset.pretty(rec['label'])}**")
        n1, n2 = st.columns(2)
        if n1.button("Previous", width="stretch", disabled=s.lab_pos == 0):
            s.lab_pos -= 1
            st.rerun()
        if n2.button("Next", width="stretch", disabled=s.lab_pos >= len(ids) - 1):
            s.lab_pos += 1
            st.rerun()
        st.write("Set category")
        grid = st.columns(2)
        for i, lab in enumerate(labels + [dataset.UNLABELLED]):
            if grid[i % 2].button(dataset.pretty(lab), key=f"set_{lab}", width="stretch",
                                  type="primary" if lab == rec["label"] else "secondary"):
                changed = lab != rec["label"]
                dataset.set_label(ds, key, lab)
                # With a category filter on, a relabelled image leaves the list and the next one slides in.
                if (show == "All" or not changed) and s.lab_pos < len(ids) - 1:
                    s.lab_pos += 1
                s.lab_note = f"{rec['name']}: {dataset.pretty(lab)}" + ("" if changed else " (unchanged)")
                st.rerun()
        st.caption("Choosing a category moves to the next image.")

with many:
    df = dataset.to_frame(ds)[["id", "name", "label", "split", "origin"]].sort_values(["label", "name"]).set_index("id")
    st.write("Change any category in the table, then apply. Rows can be sorted by clicking a heading.")
    s.setdefault("table_round", 0)
    edited = st.data_editor(df, hide_index=True, width="stretch", height=420, disabled=["name", "split", "origin"], key=f"tab{s.table_round}",
                            column_config={"name": "File", "split": "Split", "origin": "Origin",
                                           "label": st.column_config.SelectboxColumn("Category", options=labels + [dataset.UNLABELLED], required=True)})
    diff = edited.index[edited.label != df.label]
    if st.button(f"Apply {len(diff)} changes", type="primary", disabled=len(diff) == 0):
        for k in diff:
            dataset.set_label(ds, k, edited.label[k])
        s.table_round += 1
        s.lab_note = f"{len(diff)} labels changed. Train the models again to use them."
        st.rerun()

with cats:
    with st.form("newcat", clear_on_submit=True):
        name = st.text_input("New category", placeholder="for example: stain")
        if st.form_submit_button("Add category"):
            clean = dataset.clean_label(name)
            if not clean or clean == dataset.UNLABELLED:
                st.error("Enter a name with letters or digits.")
            elif clean in labels:
                st.error("This category exists already.")
            else:
                s.extra_labels.append(clean)
                s.rules.reject_labels.append(clean)
                s.lab_note = f"Category {dataset.pretty(clean)} added. New categories count as defects; change that in the inspection rules."
                st.rerun()
    with st.form("move"):
        st.write("Move every image from one category to another")
        a, b = st.columns(2)
        src = a.selectbox("From", dataset.classes_of(ds), format_func=dataset.pretty)
        dst = b.selectbox("To", labels, index=min(1, len(labels) - 1), format_func=dataset.pretty)
        if st.form_submit_button("Move images"):
            if src == dst or src is None:
                st.error("Choose two different categories.")
            else:
                moved = [k for k, r in ds.items() if r["label"] == src]
                for k in moved:
                    dataset.set_label(ds, k, dst)
                s.lab_note = f"{len(moved)} images moved to {dataset.pretty(dst)}."
                st.rerun()
