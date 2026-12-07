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

Robot test 2026-11-24 taught two things:
  * The gripper reference must be ABSOLUTE (`rest_gripper`, 2.6 measured on the
    recordings). The pose captured at connect is taken with the torque OFF, and
    there the gripper reads about 12, not 2.6. Using it shifted every gripper
    threshold by ~10 and made the phases wrong on the real arm.
  * "Done" must not depend on seeing every gripper phase. If the arm went far
    out (`far` degrees) and is back in the rest pose for `hold_s`, the move is
    finished, even if a gripper phase was missed.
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
    release_rise: float = 2.0    # release = gripper opens this much above its carry value (real arm: ~2.5)
    rest_gripper: Optional[float] = 2.6   # ABSOLUTE gripper value at rest (None = first sample)
    far: float = 50.0            # degrees: the arm really went out to the board (holes are ~100+ away)
    still_deg: float = 1.5       # moved less than this (every joint) = standing still
    grasp_settle_s: float = 0.3  # gripper must stay closed this long to count as a grasp
    # 7 Dec robot test: after the release ACT parks 9-16 deg off the exact rest pose (wrist, elbow), so
    # "within `back`" never came and the robot waited up to 25 s ("it is just stuck"). Within
    # `home_loose` for hold_s = home; the runtime then drives the last degrees to the exact rest pose.
    home_loose: float = 20.0
    # The bins are on this side: an opening gripper only counts as the RELEASE when the shoulder pan
    # is at least this far from rest towards the bins (+ = larger pan). At the holder it is the model
    # re-grasping (7 Dec, move 4: "released" at the hole, then fumbled). None/0 = off.
    bin_side_pan: Optional[float] = 25.0

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> "PhaseConfig":
        d = dict(d or {})
        out = {}
        for k, v in d.items():
            if k in cls.__dataclass_fields__:
                out[k] = None if v is None else float(v)
        return cls(**out)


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
        if self.rest_gripper is None and self.cfg.rest_gripper is not None:
            self.rest_gripper = float(self.cfg.rest_gripper)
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
        self.grasp_missing = False       # came home from far away without a visible grasp
        # "Far out and back home = done" shortcut. Off when switching at the release: there the
        # new tracker starts over the bin and the arm's way home would count as a finished pick.
        self.came_home_done = True
        self.regrasps = 0                # the gripper closed on nothing and the policy tried again
        self._empty_seen = False
        self._closing_since: Optional[float] = None
        self._closing_info: tuple = (0.0, 0.0)
        self._closing_vals: List[float] = []
        self.rest_since: Optional[float] = None   # since when the arm is within `leave` of rest
        self.left_rest_at: Optional[float] = None
        self._motion_ref: Optional[List[float]] = None
        self.last_motion: Optional[float] = None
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
        # motion: remember when any joint last moved more than still_deg
        js = [float(j) for j in joints] + [float(gripper)]
        if self._motion_ref is None or max(abs(a - b) for a, b in zip(js, self._motion_ref)) > c.still_deg:
            self._motion_ref, self.last_motion = js, now
        if away <= c.leave:
            self.rest_since = self.rest_since if self.rest_since is not None else now
        else:
            self.rest_since = None
        p = self.phase

        home_now = away <= c.back or (away <= (c.home_loose or 0.0) and self.still_for(now) >= c.hold_s)
        if p in ("REACH", "GRASP", "CARRY") and self.came_home_done and self.went_far and home_now:
            # Back home from far away although a gripper phase was not seen: finished.
            if p == "REACH":
                self.grasp_missing = True
            else:
                self.release_missing = True
            self._go("RETURN", now, away, gripper)
        elif p == "REST" and away > c.leave:
            self.left_rest_at = now
            self._go("REACH", now, away, gripper)
        elif p == "REACH":
            if self.need_close_first:
                if g < c.closed_below:
                    self.need_close_first = False
            elif g > c.open_above:
                self.gripper_opened = True
                self._closing_since = None
            elif self.gripper_opened and g < c.closed_below:
                # Count it only when the gripper STAYS closed (a short dip while it moves is no grasp).
                if self._closing_since is None:
                    self._closing_since, self._closing_info, self._closing_vals = now, (away, gripper), []
                self._closing_vals.append(g)
                if now - self._closing_since >= c.grasp_settle_s:
                    t_close = self._closing_since
                    self._closing_since = None
                    self._go("GRASP", t_close, *self._closing_info)
                    self.last_change = now
                    self.carry_grip = list(self._closing_vals)   # how far it closed = pill or not
            else:
                self._closing_since = None
        elif p == "GRASP":
            self._go("CARRY", now, away, gripper)
        elif p == "CARRY":
            level = self._carry_level()
            self.carry_grip.append(g)
            if g > c.open_above or (level is not None and g > level + c.release_rise):
                at_holder = bool(c.bin_side_pan) and self.rest_joints is not None and \
                    float(joints[0]) - self.rest_joints[0] < float(c.bin_side_pan)
                if at_holder and not (level is not None and level <= c.pill_above):
                    # still over the holder: the model opens to grasp again, it did not let go over a bin
                    self.regrasps += 1
                    self.carry_grip = []
                    self.gripper_opened = g > c.open_above
                    self._go("REACH", now, away, gripper, label="REGRASP")
                elif level is not None and level <= c.pill_above:
                    # It closed on nothing (empty grasp) and opens again: a new try, not a release.
                    self.regrasps += 1
                    self.carry_grip = []
                    self._empty_seen = True
                    self.gripper_opened = g > c.open_above
                    self._go("REACH", now, away, gripper, label="REGRASP")
                else:
                    self._go("RELEASE", now, away, gripper)
            elif home_now and self.went_far:
                # Back home without a visible release (e.g. it never opened over the bin).
                self.release_missing = True
                self._go("RETURN", now, away, gripper)
        elif p == "RELEASE":
            if g < c.closed_below or away < c.leave:
                self._go("RETURN", now, away, gripper)
        if self.phase == "RETURN":
            if away <= max(c.back, c.home_loose or 0.0):
                self.close_since = self.close_since if self.close_since is not None else now
                if now - self.close_since >= c.hold_s:
                    self._go("DONE", now, away, gripper)
            else:
                self.close_since = None
        return self.phase

    def _go(self, phase: str, now: float, away: float, gripper: float, label: Optional[str] = None) -> None:
        self.phase = phase
        self.last_change = now
        t0 = now if self.t0 is None else self.t0
        self.events.append(PhaseEvent(label or phase, round(now - t0, 3), round(away, 1), round(gripper, 1)))

    # ------------------------------------------------------------ output --
    @property
    def done(self) -> bool:
        return self.phase == "DONE"

    @property
    def left_rest(self) -> bool:
        return self.phase != "REST"

    @property
    def went_far(self) -> bool:
        """The arm went out to the board (it may have touched a pill)."""
        return self.max_away >= self.cfg.far

    def still_for(self, now: Optional[float] = None) -> float:
        """Seconds since any joint moved more than still_deg."""
        now = time.monotonic() if now is None else now
        return 0.0 if self.last_motion is None else now - self.last_motion

    def at_rest_for(self, now: Optional[float] = None) -> float:
        """Seconds the arm has been within `leave` degrees of rest (0 = it is away now)."""
        now = time.monotonic() if now is None else now
        return 0.0 if self.rest_since is None else now - self.rest_since

    def seconds_in_phase(self, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else now
        return 0.0 if self.last_change is None else now - self.last_change

    def pill_held(self) -> Optional[bool]:
        """After CARRY started: was something in the gripper? None = cannot tell yet."""
        level = self._carry_level()
        if level is None:
            return False if self._empty_seen else None     # its last closing was on nothing
        return level > self.cfg.pill_above

    def reached(self, phase: str) -> bool:
        return PHASES.index(self.phase) >= PHASES.index(phase)

    def summary(self) -> Dict:
        return {"phase": self.phase, "events": [e.__dict__ for e in self.events],
                "max_away": round(self.max_away, 1), "pill_held": self.pill_held(),
                "release_missing": self.release_missing, "grasp_missing": self.grasp_missing,
                "regrasps": self.regrasps}


def split_observation(obs: Dict[str, float]) -> tuple:
    """LeRobot observation dict -> ([5 arm joints], gripper)."""
    joints = [float(obs[f"{j}.pos"]) for j in JOINTS]
    return joints, float(obs[f"{GRIPPER}.pos"])
