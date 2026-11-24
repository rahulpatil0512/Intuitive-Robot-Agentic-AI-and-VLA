"""Follow one pick-and-place from the arm's own numbers (joints + gripper).

No camera needed. The phases, in order:

    REST      the arm is in its rest pose (where it started)
    REACH     it left the rest pose and goes to the pill
    GRASP     the gripper opened and closed again (on the pill, we hope)
    CARRY     it carries the pill to the bin
    RELEASE   the gripper opened again over the bin
    RETURN    going back
    DONE      back in the rest pose for `hold_s` seconds

Numbers measured on the 48 recorded episodes (python main.py phase-check):
the gripper is about 2.6 at rest (closed, empty), opens to 16-30 over the
hole, closes to about 9 ON the pill (the pill keeps it partly open), opens to
about 16 over the bin, and closes to about 3 at rest. So a gripper that
closes to about 3 after the grasp holds NO pill: `pill_held` tells you that.

Joint units are LeRobot's (degrees for the arm, 0..100 for the gripper).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

PHASES = ["REST", "REACH", "GRASP", "CARRY", "RELEASE", "RETURN", "DONE"]
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER = "gripper"


@dataclass
class PhaseConfig:
    leave: float = 15.0          # degrees away from rest = "left the rest pose"
    back: float = 8.0            # degrees: "back in the rest pose"
    hold_s: float = 1.0          # ... for this long = DONE
    open_above: float = 10.0     # gripper opened = above rest value + this
    closed_below: float = 8.5    # gripper closed = below rest value + this
    pill_above: float = 3.0      # closed but above rest value + this = a pill is in it
    release_rise: float = 3.0    # release = gripper opens this much above its carry value

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> "PhaseConfig":
        d = dict(d or {})
        return cls(**{k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class PhaseEvent:
    phase: str
    t: float                     # seconds since the tracker started
    away: float
    gripper: float


@dataclass
class PhaseTracker:
    """Feed it one sample per control tick with `update()`."""
    cfg: PhaseConfig = field(default_factory=PhaseConfig)
    rest_joints: Optional[List[float]] = None    # None = the first sample is the rest pose
    rest_gripper: Optional[float] = None

    def __post_init__(self) -> None:
        self.phase = "REST"
        self.events: List[PhaseEvent] = []
        self.t0: Optional[float] = None
        self.last_change: Optional[float] = None
        self.close_since: Optional[float] = None
        self.gripper_opened = False
        self.carry_grip: List[float] = []
        self.max_away = 0.0
        self.last_away = 0.0
        self.last_gripper = 0.0
        self.release_missing = False
        # Continuous mode: the next pick starts with the gripper still open from the
        # release, so an opening only counts after the gripper was closed once.
        self.need_close_first = False

    def _carry_level(self) -> Optional[float]:
        """Typical gripper value while carrying (median of the first samples), None = too early."""
        if len(self.carry_grip) < 5:
            return None
        values = sorted(self.carry_grip[:60])
        return values[len(values) // 2]

    # ------------------------------------------------------------- input --
    def update(self, joints: Sequence[float], gripper: float, now: Optional[float] = None) -> str:
        now = time.monotonic() if now is None else float(now)
        if self.t0 is None:
            self.t0 = self.last_change = now
        if self.rest_joints is None:
            self.rest_joints = [float(j) for j in joints]
        if self.rest_gripper is None:
            self.rest_gripper = float(gripper)
        away = max(abs(float(a) - b) for a, b in zip(joints, self.rest_joints))
        g = float(gripper) - self.rest_gripper
        self.last_away, self.last_gripper = away, float(gripper)
        self.max_away = max(self.max_away, away)
        c = self.cfg
        p = self.phase

        if p == "REST" and away > c.leave:
            self._go("REACH", now, away, gripper)
        elif p == "REACH":
            if self.need_close_first:
                if g < c.closed_below:
                    self.need_close_first = False
            elif g > c.open_above:
                self.gripper_opened = True
            elif self.gripper_opened and g < c.closed_below:
                self._go("GRASP", now, away, gripper)
        elif p == "GRASP":
            self._go("CARRY", now, away, gripper)
        elif p == "CARRY":
            level = self._carry_level()
            self.carry_grip.append(g)
            if g > c.open_above or (level is not None and g > level + c.release_rise):
                self._go("RELEASE", now, away, gripper)
            elif away <= c.back:
                # Back home without a visible release (e.g. it never opened over the bin).
                self.release_missing = True
                self._go("RETURN", now, away, gripper)
        elif p == "RELEASE":
            if g < c.closed_below or away < c.leave:
                self._go("RETURN", now, away, gripper)
        if self.phase == "RETURN":
            if away <= c.back:
                self.close_since = self.close_since if self.close_since is not None else now
                if now - self.close_since >= c.hold_s:
                    self._go("DONE", now, away, gripper)
            else:
                self.close_since = None
        return self.phase

    def _go(self, phase: str, now: float, away: float, gripper: float) -> None:
        self.phase = phase
        self.last_change = now
        t0 = now if self.t0 is None else self.t0
        self.events.append(PhaseEvent(phase, round(now - t0, 3), round(away, 1), round(gripper, 1)))

    # ------------------------------------------------------------ output --
    @property
    def done(self) -> bool:
        return self.phase == "DONE"

    @property
    def left_rest(self) -> bool:
        return self.phase != "REST"

    def seconds_in_phase(self, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else now
        return 0.0 if self.last_change is None else now - self.last_change

    def pill_held(self) -> Optional[bool]:
        """After CARRY started: was something in the gripper? None = cannot tell yet."""
        level = self._carry_level()
        return None if level is None else level > self.cfg.pill_above

    def reached(self, phase: str) -> bool:
        return PHASES.index(self.phase) >= PHASES.index(phase)

    def summary(self) -> Dict:
        return {"phase": self.phase, "events": [e.__dict__ for e in self.events],
                "max_away": round(self.max_away, 1), "pill_held": self.pill_held(),
                "release_missing": self.release_missing}


def split_observation(obs: Dict[str, float]) -> tuple:
    """LeRobot observation dict -> ([5 arm joints], gripper)."""
    joints = [float(obs[f"{j}.pos"]) for j in JOINTS]
    return joints, float(obs[f"{GRIPPER}.pos"])
