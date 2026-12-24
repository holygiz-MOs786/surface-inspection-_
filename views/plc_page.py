import random
import time

import streamlit as st

from core import dataset, inspection
from core import processing as ip
from core.plc import CAMERA, REJECT, SENSOR, VISION_TIME, LinePLC
from core.plc_link import SimulatedLink
from views import ui
from views.line_view import line_view

TICK = 0.3
s = st.session_state
plc: LinePLC = s.plc

ui.header("PLC and actuator simulation",
          "Software simulation, no hardware connected. The model inspects every part live, and the simulated PLC acts on its decision.")

model = ui.active_model()
if model is None:
    ui.model_picker("plc_model")
    st.stop()

# --- part supply --------------------------------------------------------------
test = {k: r for k, r in s.ds.items() if r["split"] == "test"} or {k: r for k, r in s.ds.items() if r["label"] != dataset.UNLABELLED} or s.ds
good = sorted(k for k, r in test.items() if r["label"] == "normal")
bad = sorted(k for k, r in test.items() if r["label"] != "normal")
if not test:
    st.info("The dataset is empty. Add images on the Dataset management page.")
    st.stop()

with st.expander("Line settings"):
    a, b, c = st.columns(3)
    for name, val in (("plc_speed", plc.speed), ("plc_gap", plc.spacing), ("plc_manual", plc.manual), ("plc_auto", plc.auto_feed),
                      ("plc_off", plc.vision_offline), ("plc_rate", s.get("plc_rate_kept", 40))):
        s.setdefault(name, val)
    plc.speed = a.slider("Belt speed (% of the line per second)", 5.0, 20.0, step=1.0, key="plc_speed")
    plc.spacing = a.slider("Distance between parts (% of the line)", 25.0, 80.0, step=5.0, key="plc_gap")
    s.plc_rate_kept = b.slider("Share of defective parts supplied (%)", 0, 100, step=10, key="plc_rate", disabled=not (good and bad))
    plc.auto_feed = b.toggle("Load parts automatically", key="plc_auto")
    plc.manual = c.toggle("Manual triggers", key="plc_manual", help="The belt waits at the sensor and at the camera until you press the trigger.")
    plc.vision_offline = c.toggle("Simulate a vision system failure", key="plc_off",
                                  help="No result reaches the PLC. Parts are then rejected as a precaution.")
    st.caption(f"Model: {model.kind}, with the rules set on the Live inspection page. Parts come from held-out test images. "
               f"A fixed {VISION_TIME} s is allowed for capture and transfer, so each step can be followed; real processing time is shown with each result.")


def feed():
    """Next part. Defective ones are spread evenly, so a short demonstration always shows both outcomes."""
    s.plc_debt = s.get("plc_debt", 20) + s.plc_rate_kept
    want_bad = s.plc_debt >= 100
    if want_bad:
        s.plc_debt -= 100
    pool = (bad if want_bad else good) or good or bad
    fresh = [k for k in pool if k != s.get("plc_last_fed")] or pool
    s.plc_last_fed = random.choice(fresh)
    return s.plc_last_fed


link = SimulatedLink(plc, VISION_TIME)


def vision(part):
    """Called by the PLC's camera trigger. Runs the real model on the part's image."""
    rec = s.ds.get(part.image)
    if rec is None:
        return None  # image was removed: the PLC then rejects as a precaution
    res = inspection.inspect(ip.decode(rec["data"]), model, s.rules)
    actual = "" if rec["label"] == dataset.UNLABELLED else rec["label"]
    ui.add_history(inspection.history_row(res, rec["name"], "PLC simulation", actual))
    s.plc_last = {"id": part.id, "res": res, "actual": actual}
    link.send_result(part.id, res.decision, res.confidence)
    return None  # the link has delivered it


def is_live():
    return plc.running or plc.cylinder > 0


live = is_live()
if not live:
    s.plc_tick = None


HELP = f"""
- **Sensor (position {SENSOR:.0f}).** Detects the part and starts tracking it by number.
- **Camera (position {CAMERA:.0f}).** The PLC triggers the image. The vision system runs the selected model on it.
- **Decision.** The result returns with its part number, so the right part is rejected even with several on the belt.
- **Reject station (position {REJECT:.0f}).** A FAIL opens the valve, and the belt waits until the cylinder is home again.
- **Fail-safe.** A part that arrives here without a result is rejected, never passed.
- **Emergency stop.** Motor and valve lose power. After release, a reset and a new Start are both needed. In a real machine this is a hard-wired safety circuit, not only software.
- **Real PLC later.** `core/plc_link.py` holds the register map and a Modbus TCP template with the same `send_result` call. It has not been tried on physical hardware.
"""


# Everything below the settings sits in the fragment: elements after it could vanish
# when a timed refresh interrupts a full page run.
@st.fragment(run_every=TICK if live else None)
def cell():
    now = time.monotonic()
    before = s.get("plc_tick")
    s.plc_tick = now
    if live and before:
        plc.advance(min(now - before, 1.0), vision, feed)

    c = st.columns([1, 1, 1, 1, 1.2])
    act = None
    if c[0].button("Start conveyor", type="primary", width="stretch", disabled=plc.running or plc.needs_reset):
        act = plc.start
    if c[1].button("Stop conveyor", width="stretch", disabled=not plc.running):
        act = plc.stop
    wait = plc.waiting_for()
    if c[2].button("Trigger sensor", width="stretch", disabled=wait != "sensor", type="primary" if wait == "sensor" else "secondary"):
        act = plc.trigger_sensor
    if c[3].button("Trigger camera", width="stretch", disabled=wait != "camera", type="primary" if wait == "camera" else "secondary"):
        act = plc.trigger_camera
    if not plc.needs_reset:
        if c[4].button("EMERGENCY STOP", key="estop", width="stretch"):
            act = plc.press_estop
    elif plc.estop:
        if c[4].button("Release emergency stop", width="stretch", type="primary"):
            act = plc.release_estop
    elif c[4].button("Reset safety", width="stretch", type="primary"):
        act = plc.reset
    if act:
        act()
        st.rerun()  # whole page, so the update timer starts or stops
    if live and not is_live():
        st.rerun()

    wait = plc.waiting_for()
    tags = {t["address"]: t["state"] for t in plc.tags()}
    message = ("Emergency stop active" if plc.estop else "Reset needed" if plc.needs_reset else f"Waiting for {wait} trigger" if wait and plc.running
               else "Reject valve on" if plc.valve else "Processing image" if any(p.stage == "waiting_result" for p in plc.parts)
               else f"Last result: {plc.last_decision}" if plc.last_decision else "Running" if plc.running else "Idle, press Start")
    line_view({"parts": [{"id": p.id, "x": p.x, "y": p.y, "decision": p.decision,
                          "thumb": ui.thumb_uri(s.ds[p.image]["data"]) if p.image in s.ds else ""} for p in plc.parts],
               "cylinder": plc.cylinder, "step": plc.step_name(), "sensor": tags["I0.2"], "flash": tags["Q0.1"], "message": message,
               "red": tags["Q0.4"], "green": tags["Q0.3"], "amber": bool(wait) or plc.cylinder > 0, "tick": TICK, "live": live, "belt": plc.belt})

    m = st.columns(5)
    m[0].metric("Total inspected", plc.inspected)
    m[1].metric("Accepted", plc.accepted)
    m[2].metric("Rejected", plc.rejected)
    m[3].metric("On the belt", len(plc.parts))
    m[4].metric("No vision result", plc.timeouts, help="Rejected as a precaution. Also counted under rejected.")

    a, b, d = st.columns([1.15, 1.1, 1.2], gap="medium")
    with a:
        st.subheader("Last inspected part")
        last = s.get("plc_last")
        if last:
            res = last["res"]
            ui.verdict(res.decision, f"Part {last['id']}: {dataset.pretty(res.label)}, {res.confidence:.0%} confidence, {res.milliseconds:.0f} ms")
            st.image(res.overlay, width="stretch")
            if last["actual"] and last["actual"] != res.label:
                st.caption(f"Known category: {dataset.pretty(last['actual'])}. The model was wrong here.")
        else:
            ui.verdict("READY", "Start the conveyor. The first part reaches the camera after a few seconds.")
    with b:
        st.subheader("PLC inputs and outputs")
        ui.io_table(plc.tags())
        st.caption(f"Scan cycle {plc.scans:,}, simulated at 20 ms per scan")
    with d:
        st.subheader("Event log")
        if plc.events:
            ui.event_log(plc.events[-40:])
        else:
            st.write("No events yet.")

    a, b = st.columns(2)
    if a.button("Load one part", width="stretch", help="Useful when automatic loading is off."):
        if not plc.load_part(feed()):
            st.warning("The infeed is occupied. Let the belt move first.")
        else:
            st.rerun()
    if b.button("Clear line and reset counters", width="stretch", disabled=plc.running):
        plc.clear()
        s.pop("plc_last", None)
        s.pop("plc_debt", None)
        st.rerun()

    with st.expander("How the control logic works"):
        st.markdown(HELP)


cell()
