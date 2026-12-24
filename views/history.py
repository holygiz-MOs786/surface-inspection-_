from datetime import datetime, timezone
import html

import pandas as pd
import streamlit as st

from views import ui

s = st.session_state
ui.header("Inspection history and reports", "Every inspection from Live inspection and the PLC simulation in this session.")
st.info("Streamlit Community Cloud keeps nothing permanently. This list disappears when the page is reloaded, the app sleeps or it restarts. "
        "Download the CSV to keep it.")
if not s.history:
    st.write("No inspections yet.")
    st.page_link(ui.PAGES["inspection"])
    st.page_link(ui.PAGES["plc"])
    st.stop()

df = pd.DataFrame(s.history)
f = st.columns(3)
src = f[0].multiselect("Source", sorted(df.source.unique()), placeholder="All")
dec = f[1].multiselect("Decision", ["PASS", "FAIL"], placeholder="All")
mod = f[2].multiselect("Model", sorted(df.model.unique()), placeholder="All")
for col, chosen in (("source", src), ("decision", dec), ("model", mod)):
    if chosen:
        df = df[df[col].isin(chosen)]
if df.empty:
    st.write("No inspections match these filters.")
    st.stop()

passed = int((df.decision == "PASS").sum())
c = st.columns(4)
c[0].metric("Inspected", len(df))
c[1].metric("Passed", passed)
c[2].metric("Failed", len(df) - passed)
c[3].metric("Pass rate", f"{passed / len(df):.0%}")

known = df[df.known_label != ""]
a, b = st.columns(2, gap="large")
with a:
    st.subheader("Results per category")
    counts = df.category.value_counts().rename_axis("Category").reset_index(name="Inspections")
    ui.hbar(counts, "Category", "Inspections")
with b:
    st.subheader("Checked against known labels")
    if len(known):
        bad = known.known_label != "Normal"
        missed, false = int((bad & (known.decision == "PASS")).sum()), int((~bad & (known.decision == "FAIL")).sum())
        x, y, z = st.columns(3)
        x.metric("Category correct", f"{(known.category == known.known_label).mean():.0%}")
        y.metric("Defects passed", f"{missed} of {int(bad.sum())}")
        z.metric("Good rejected", f"{false} of {int((~bad).sum())}")
        st.caption("Possible only for dataset and demo images, where the true category is known.")
    else:
        st.write("None of these images has a known category.")

st.subheader("Inspections")
st.dataframe(df.iloc[::-1], hide_index=True, width="stretch", height=320,
             column_config={"time_utc": "Time (UTC)", "confidence": st.column_config.NumberColumn("confidence", format="percent"),
                            "defect_probability": st.column_config.NumberColumn("defect probability", format="percent")})
if s.history_dropped:
    st.caption(f"The oldest {s.history_dropped} rows were dropped to limit memory.")

stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")


def report() -> str:
    table = counts.to_html(index=False, border=0)
    rows = df.iloc[::-1].head(200).to_html(index=False, border=0)  # pandas escapes the cell text
    return f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Inspection report</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;margin:32px;color:#1B2329}}table{{border-collapse:collapse;margin:8px 0 24px}}
td,th{{border-bottom:1px solid #CDD3D8;padding:4px 10px;text-align:left;font-size:12px}}</style>
<h1>Surface inspection report</h1><p>Created {html.escape(datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M'))} UTC.
Bundled images are synthetic and the PLC line is a software simulation.</p>
<p><b>{len(df)}</b> inspected, <b>{passed}</b> passed, <b>{len(df) - passed}</b> failed, pass rate <b>{passed / len(df):.0%}</b>.</p>
<h2>Results per category</h2>{table}<h2>Latest inspections (up to 200)</h2>{rows}</html>"""


a, b, d = st.columns(3)
a.download_button("Download CSV", ui.csv_bytes(df), f"inspection_history_{stamp}.csv", "text/csv", type="primary", width="stretch")
b.download_button("Download report (HTML)", report(), f"inspection_report_{stamp}.html", "text/html", width="stretch",
                  help="Open it in a browser. Use Print to save it as a PDF.")
with d.popover("Clear history", width="stretch"):
    st.write("This removes all rows from this session.")
    if st.button("Clear now", type="primary"):
        s.history, s.history_dropped = [], 0
        st.rerun()
