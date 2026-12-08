"""Simulated arm and table for desk tests (no camera, no motors).

SimEyes: a pretend table as data. SimArm: a pretend arm with the same interface as the real
one (move, estop, soft_stop, go_home, busy, status), so the brain and the hands run unchanged.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

from robot.senses.perception import Hole, Scene


class SimEyes:
    """A pretend table for testing the agent without camera or robot."""

    def __init__(self, layout: Dict[str, str], uncertain: Optional[List[str]] = None) -> None:
        self.layout = dict(layout)            # hole name -> colour ("" = empty)
        self.uncertain = set(uncertain or [])
        self.bins: Dict[int, List[str]] = {}

    def look(self, use_vlm: bool = True, **_: Any) -> Scene:
        return Scene(holes=[Hole(name=n, occupied=bool(c), color=c or None,
                                 uncertain=n in self.uncertain) for n, c in self.layout.items()])

    def bin_gained(self, before: Scene, after: Scene, bin_: int, color: Optional[str]) -> Optional[bool]:
        return None


class _SimResult:
    def __init__(self, outcome: str, first_motion_s: Optional[float] = None) -> None:
        self.outcome, self.first_motion_s, self.note = outcome, first_motion_s, ""

    @property
    def ok(self) -> bool:
        return self.outcome == "done"


class SimArm:
    """A pretend arm: 'moves' the pill in the pretend table (SimEyes, or live.SimTable).

    move_s > 0: the move takes that long and goes through the arm phases, so the live
    view and the live detection see a "busy" arm (chat --sim with the live window).
    rest_s > 0: first it waits at rest that long (like the real model's learned wait), so
    pause/cancel "before the arm left its rest pose" can be tested.
    Phase 4: emergency stop, soft stop (pause/cancel at rest) and go home, like the real arm.
    """

    PHASES = ("REACH", "GRASP", "CARRY", "RELEASE", "RETURN")

    def __init__(self, eyes: Any, fail_times: int = 0, move_s: float = 0.0, rest_s: float = 0.0) -> None:
        self.eyes, self.fail_times, self.moves = eyes, fail_times, []
        self.move_s, self.rest_s = float(move_s), float(rest_s)
        self.state: Dict[str, Any] = {"state": "idle", "phase": "", "target": ""}
        self.last: Optional[_SimResult] = None
        self._estop = threading.Event()
        self._soft = threading.Event()
        self._hold = threading.Event()                # a hand in the way (like VLARuntime.hold)
        self.holds: List[str] = []
        self.estops: List[str] = []
        self.homes = 0

    def ready(self) -> Optional[str]:
        if self._estop.is_set():
            return "The emergency stop is active. Tell me to go home first."
        return None

    def status(self) -> Dict[str, Any]:
        return dict(self.state)

    def busy(self) -> bool:
        return self.state.get("state") == "moving"

    def estop(self, reason: str = "") -> None:
        self.estops.append(reason)
        self._estop.set()

    def soft_stop(self) -> None:
        self._soft.set()

    def hold(self, on: bool, reason: str = "") -> None:
        if on:
            self.holds.append(reason)
            self._hold.set()
        else:
            self._hold.clear()

    def _held(self) -> str:
        """Like the real arm: wait while held (at rest, reaching or grasping)."""
        if self._hold.is_set():
            self.state["held"] = "hold"
        while self._hold.is_set():
            if self._estop.is_set():
                return "estop"
            time.sleep(0.005)
        self.state.pop("held", None)
        return ""

    def go_home(self) -> bool:
        self.homes += 1
        self._estop.clear()
        self.state = {"state": "idle", "phase": "", "target": ""}
        return True

    def _wait(self, seconds: float) -> str:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self._estop.is_set():
                return "estop"
            time.sleep(0.005)
        return ""

    def _pretend_motion(self, hole: str, bin_: int) -> str:
        self.state = {"state": "moving", "phase": "REST", "target": f"{hole} -> bin {bin_}"}
        end = time.monotonic() + self.rest_s
        while time.monotonic() < end:
            if self._estop.is_set():
                return "estop"
            if self._soft.is_set():
                return "cancelled"
            time.sleep(0.005)
        if self._held():
            return "estop"
        step = self.move_s / len(self.PHASES)
        for ph in self.PHASES:
            self.state["phase"] = ph
            if ph in ("REACH", "GRASP") and self._held():
                return "estop"
            if hasattr(self.eyes, "arm_over"):
                self.eyes.arm_over = ph in ("REACH", "GRASP")
            if self._wait(step):
                return "estop"
        return ""

    def move(self, color: Optional[str], hole: str, bin_: int) -> int:
        self.moves.append((color, hole, bin_))
        print(f"   [simulated arm] pick {color} from {hole} -> bin {bin_}")
        self._soft.clear()
        try:
            if self._estop.is_set():
                self.last = _SimResult("needs_home")
                return 1
            stopped = self._pretend_motion(hole, bin_) if (self.move_s > 0 or self.rest_s > 0) else ""
            if stopped:
                self.last = _SimResult(stopped)
                return 1
            self.last = _SimResult("done", 0.0)
            return self._result(hole, bin_)
        finally:
            self._soft.clear()
            if hasattr(self.eyes, "arm_over"):
                self.eyes.arm_over = False
            if not self._estop.is_set():
                self.state = {"state": "idle", "phase": "", "target": ""}
            else:
                self.state = {"state": "estop", "phase": "", "target": ""}

    def _result(self, hole: str, bin_: int) -> int:
        if self.fail_times > 0:
            self.fail_times -= 1
            return 0                          # arm ran, but the pill is still there
        if str(hole).startswith("spot:"):
            # pick-from-anywhere (pretend): the loose pill nearest to that point goes into the bin
            from robot.body.target import parse_spot
            x, y, _ = parse_spot(hole) or (0, 0, None)
            loose = getattr(self.eyes, "loose", None)
            if loose:
                with getattr(self.eyes, "_lock"):
                    i = min(range(len(loose)), key=lambda k: (loose[k][1] - x) ** 2 + (loose[k][2] - y) ** 2)
                    color = loose.pop(i)[0]
                self.eyes.bins.setdefault(bin_, []).append(color)
            return 0
        self.eyes.bins.setdefault(bin_, []).append(self.eyes.layout.get(hole, ""))
        self.eyes.layout[hole] = ""
        return 0
