"""The seam between the vision system and a PLC.

The app uses SimulatedLink. ModbusTcpLink shows where a real PLC would connect:
it writes the same result to holding registers. It is NOT used by the app, needs
the optional package `pymodbus`, and has not been tried on physical hardware.

Register map (holding registers, zero-based)
  0  heartbeat     counts up with every result, so the PLC can spot a dead PC
  1  part id       low 16 bits
  2  result        0 = none, 1 = PASS, 2 = FAIL
  3  confidence    percent x 100
  4  sequence      written LAST; the PLC reads 0-3 only when this value changes
"""
from __future__ import annotations

from typing import Protocol

RESULT_CODE = {"PASS": 1, "FAIL": 2}


class PlcLink(Protocol):
    def send_result(self, part_id: int, decision: str, confidence: float) -> bool: ...


class SimulatedLink:
    """Hands the result to the software PLC in this app."""

    def __init__(self, plc, delay: float = 0.0):
        self.plc, self.delay = plc, delay

    def send_result(self, part_id, decision, confidence):
        self.plc.receive_result(part_id, decision, f"confidence {confidence:.0%}", self.delay)
        return True


def encode(part_id: int, decision: str, confidence: float, heartbeat: int) -> list[int]:
    """Pure function, so the register layout can be tested without a PLC."""
    return [heartbeat & 0xFFFF, part_id & 0xFFFF, RESULT_CODE[decision], round(max(0, min(1, confidence)) * 10000)]


class ModbusTcpLink:
    """Template for a real PLC: `pip install pymodbus` (3.x), then check it on your device."""

    def __init__(self, host: str, port: int = 502, timeout: float = 1.0):
        from pymodbus.client import ModbusTcpClient  # optional dependency
        self.client = ModbusTcpClient(host, port=port, timeout=timeout)
        self.count = 0

    def send_result(self, part_id, decision, confidence):
        """True only when the PLC acknowledged both writes. The PLC must reject on silence."""
        try:
            if not self.client.connected and not self.client.connect():
                return False
            self.count += 1
            data = encode(part_id, decision, confidence, self.count)
            if self.client.write_registers(0, data).isError():
                return False
            return not self.client.write_register(4, self.count & 0xFFFF).isError()
        except Exception:
            return False

    def close(self):
        self.client.close()
