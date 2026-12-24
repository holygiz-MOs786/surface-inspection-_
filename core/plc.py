"""SOFTWARE simulation of a PLC, conveyor, sensor and pneumatic reject cylinder.

No physical hardware is involved. The logic follows real PLC habits: a fixed
scan cycle, input and output tags, timers, a latched emergency stop, part
tracking, and a fail-safe reject when no vision result arrives in time.

Belt positions run from 0 (infeed) to 100 (outfeed).
"""
from __future__ import annotations

from dataclasses import dataclass, field

SENSOR, CAMERA, REJECT, END = 26.0, 42.0, 72.0, 100.0
SCAN = 0.02             # seconds per scan
VISION_TIME = 0.6       # simulated acquisition + transfer + processing time
EXTEND_TIME = 0.35      # cylinder stroke
DWELL_TIME = 0.25
RETRACT_TIME = 0.35
MIN_GAP = 22.0          # smallest distance between parts, so tracking stays unambiguous


@dataclass
class Part:
    id: int
    image: str
    x: float = 0.0
    y: float = 0.0              # 0 on belt, 1 in the reject bin
    stage: str = "infeed"       # infeed, sensed, waiting_result, decided, rejecting, accepted, rejected
    decision: str = ""          # PASS / FAIL
    detail: str = ""


@dataclass
class LinePLC:
    speed: float = 12.0         # belt speed, % of line per second
    spacing: float = 34.0
    auto_feed: bool = True
    manual: bool = False        # sensor and camera wait for a push button
    vision_offline: bool = False

    running: bool = False
    estop: bool = False         # button pressed in (latched)
    needs_reset: bool = False
    clock: float = 0.0
    scans: int = 0
    parts: list = field(default_factory=list)
    next_id: int = 1
    belt: float = 0.0           # total belt travel, for the drawing only
    cylinder: float = 0.0       # 0 retracted, 1 extended
    valve: bool = False
    dwell: float = 0.0
    camera_flash: float = 0.0
    sensor_pulse: bool = False
    camera_pulse: bool = False
    inspected: int = 0
    accepted: int = 0
    rejected: int = 0
    timeouts: int = 0
    last_decision: str = ""
    pending: dict = field(default_factory=dict)   # part id -> (ready_at, decision, detail)
    events: list = field(default_factory=list)

    # --- operator buttons ---------------------------------------------------
    def start(self):
        if self.estop or self.needs_reset:
            self.log("Start refused: emergency stop is not reset")
            return False
        if not self.running:
            self.running = True
            self.log("Conveyor started")
        return True

    def stop(self):
        if self.running:
            self.running = False
            self.log("Conveyor stopped")

    def press_estop(self):
        self.estop = self.needs_reset = True
        self.running = self.valve = False
        self.dwell = 0.0
        self.log("EMERGENCY STOP pressed: motor and valve are off")

    def release_estop(self):
        """Releasing the button does not restart anything; a reset is needed too."""
        self.estop = False
        self.log("Emergency stop released, waiting for reset")

    def reset(self):
        if self.estop:
            self.log("Reset refused: release the emergency stop first")
            return False
        self.needs_reset = False
        self.log("Safety reset done, ready to start")
        return True

    def trigger_sensor(self):
        self.sensor_pulse = True

    def trigger_camera(self):
        self.camera_pulse = True

    def clear(self):
        """Remove all parts and set the counters to zero."""
        self.parts, self.pending, self.events = [], {}, []
        self.inspected = self.accepted = self.rejected = self.timeouts = 0
        self.cylinder = self.dwell = self.camera_flash = 0.0
        self.valve, self.last_decision, self.next_id = False, "", 1
        self.log("Line cleared, counters reset")

    # --- vision interface (see core/plc_link.py) -----------------------------
    def receive_result(self, part_id: int, decision: str, detail: str = "", delay: float = 0.0):
        if decision not in ("PASS", "FAIL"):
            raise ValueError("decision must be PASS or FAIL")
        self.pending[part_id] = (self.clock + delay, decision, detail)

    # --- status --------------------------------------------------------------
    def waiting_for(self) -> str:
        """In manual mode the belt holds until the operator presses a trigger."""
        if self.manual:
            for p in self.parts:
                if p.stage == "infeed" and p.x >= SENSOR:
                    return "sensor"
                if p.stage == "sensed" and p.x >= CAMERA:
                    return "camera"
        return ""

    @property
    def motor(self) -> bool:
        blocked = any(p.stage == "rejecting" for p in self.parts) or self.cylinder > 0
        return self.running and not self.waiting_for() and not blocked

    def tags(self) -> list[dict]:
        at_sensor = any(abs(p.x - SENSOR) < 5 and p.y == 0 for p in self.parts)
        rows = [
            ("I0.0", "Conveyor run request", self.running),
            ("I0.1", "Emergency stop healthy (NC contact)", not self.estop),
            ("I0.2", "Part sensor S1", at_sensor),
            ("I0.3", "Cylinder retracted S2", self.cylinder <= 0.01),
            ("I0.4", "Cylinder extended S3", self.cylinder >= 0.99),
            ("I0.5", "Vision result: PASS", self.last_decision == "PASS"),
            ("I0.6", "Vision result: FAIL", self.last_decision == "FAIL"),
            ("Q0.0", "Conveyor motor", self.motor),
            ("Q0.1", "Camera trigger", self.camera_flash > 0),
            ("Q0.2", "Reject valve", self.valve),
            ("Q0.3", "Stack light green", self.running and not self.needs_reset),
            ("Q0.4", "Stack light red", self.estop or self.needs_reset),
        ]
        return [{"address": a, "signal": n, "state": bool(v)} for a, n, v in rows]

    def step_name(self) -> int:
        """Which of the 8 workflow steps is active now (0 = idle)."""
        if any(p.stage == "rejecting" for p in self.parts) or self.cylinder > 0:
            return 7
        if self.camera_flash > 0:
            return 3
        if any(p.stage == "waiting_result" for p in self.parts):
            return 4
        if any(p.stage == "decided" and p.x < CAMERA + 14 for p in self.parts):
            return 5
        if any(p.stage == "decided" and p.decision == "PASS" and p.x > REJECT for p in self.parts):
            return 6
        if any(p.x >= SENSOR - 1 and p.stage in ("infeed", "sensed") for p in self.parts):
            return 2
        return 1 if self.motor else 0

    def log(self, text: str):
        self.events.append({"time_s": round(self.clock, 2), "event": text})
        del self.events[:-200]

    # --- scan cycle ----------------------------------------------------------
    def load_part(self, image: str) -> bool:
        if self.parts and min(p.x for p in self.parts) < MIN_GAP:
            return False
        self.parts.append(Part(self.next_id, image))
        self.log(f"Part {self.next_id} loaded")
        self.next_id += 1
        return True

    def advance(self, seconds: float, vision, feed=None):
        """Run as many scans as fit in `seconds`.

        vision(part) -> (decision, detail) or None when no answer is available.
        feed() -> image id for the next part, or None.
        """
        for _ in range(max(0, round(seconds / SCAN))):
            self._scan(vision, feed)

    def _scan(self, vision, feed):
        self.scans += 1
        sensor_btn, camera_btn = self.sensor_pulse, self.camera_pulse
        self.sensor_pulse = self.camera_pulse = False
        if self.needs_reset:
            # De-energised spring-return valve: the cylinder goes home, all else holds.
            self.cylinder = max(0.0, self.cylinder - SCAN / RETRACT_TIME)
            self.camera_flash = 0.0
            return
        self.clock += SCAN
        self.camera_flash = max(0.0, self.camera_flash - SCAN)

        if self.running and self.auto_feed and feed:
            if not self.parts or min(p.x for p in self.parts) >= max(self.spacing, MIN_GAP):
                image = feed()
                if image is not None:
                    self.load_part(image)

        self._deliver_results()
        if self.motor:
            self.belt += self.speed * SCAN
            for p in self.parts:
                if p.y == 0:
                    p.x += self.speed * SCAN

        for p in list(self.parts):
            if p.stage == "infeed" and p.x >= SENSOR:
                p.x = max(p.x, SENSOR)
                if not self.manual or sensor_btn:
                    sensor_btn = False
                    p.stage = "sensed"
                    self.log(f"Sensor S1: part {p.id} detected")
            elif p.stage == "sensed" and p.x >= CAMERA:
                if not self.manual or camera_btn:
                    camera_btn = False
                    self._capture(p, vision)
            elif p.stage == "waiting_result" and p.x >= REJECT:
                # Fail-safe: a part without an answer is never allowed through.
                p.stage, p.decision, p.detail = "decided", "FAIL", "No vision result in time"
                self.pending.pop(p.id, None)
                self.inspected += 1
                self.timeouts += 1
                self.last_decision = "FAIL"
                self.log(f"Part {p.id}: no vision result in time, rejected as a precaution")
            if p.stage == "decided" and p.decision == "FAIL" and p.x >= REJECT and self.cylinder == 0:
                p.stage, p.x = "rejecting", REJECT
                self.valve, self.dwell = True, 0.0
                self.log(f"Reject valve ON for part {p.id}")
            elif p.stage == "decided" and p.x >= END:
                p.stage = "accepted"
                self.accepted += 1
                self.parts.remove(p)
                self.log(f"Part {p.id} accepted")
        if (sensor_btn or camera_btn) and self.manual:
            self.log("Trigger ignored: no part at that station")
        self._cylinder()

    def _deliver_results(self):
        for p in self.parts:
            if p.stage == "waiting_result" and p.id in self.pending and self.clock >= self.pending[p.id][0]:
                _, p.decision, p.detail = self.pending.pop(p.id)
                p.stage = "decided"
                self.inspected += 1
                self.last_decision = p.decision
                self.log(f"PLC received {p.decision} for part {p.id} ({p.detail})")

    def _capture(self, p, vision):
        p.stage = "waiting_result"
        self.camera_flash = 0.3
        self.log(f"Camera trigger for part {p.id}")
        answer = None if self.vision_offline else vision(p)
        if answer:
            self.receive_result(p.id, *answer, delay=VISION_TIME)

    def _cylinder(self):
        part = next((p for p in self.parts if p.stage == "rejecting"), None)
        # After an emergency stop the stroke resumes only once the operator presses Start.
        if part and not self.valve and self.running and self.dwell == 0 and part.y < 1:
            self.valve = True
        if self.valve:
            self.cylinder = min(1.0, self.cylinder + SCAN / EXTEND_TIME)
            if part:
                part.y = max(part.y, self.cylinder)
            if self.cylinder > 0.999:
                self.dwell += SCAN
                if self.dwell >= DWELL_TIME:
                    self.valve, self.dwell = False, 0.0
                    if part:
                        part.stage = "rejected"
                        self.rejected += 1
                        self.parts.remove(part)
                        self.log(f"Part {part.id} rejected, cylinder returns")
        elif self.cylinder > 0:
            self.cylinder = max(0.0, self.cylinder - SCAN / RETRACT_TIME)
