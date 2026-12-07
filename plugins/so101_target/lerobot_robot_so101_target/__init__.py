"""LeRobot robot plugin: the SO-101 follower plus the 6 target numbers.

Robot types (use them like any LeRobot robot, e.g. --robot.type=so101_target):

    so101_target       the real SO-101 follower arm. Same motors, same calibration
                       file (robots/so_follower/<id>.json) as so101_follower.
    so101_target_mock  NO hardware: pretend motors that follow the commands with a
                       small lag, and recorded or blank camera pictures. For tests
                       and for running the whole program at the desk.

What it adds to the normal SO-101 follower:

  * 6 extra state numbers (target_top_left.pos ... target_bin_2.pos): which hole
    and which bin, exactly as in the converted training data (robot/body/target.py).
    The names end in ".pos" on purpose: LeRobot's rollout only passes ".pos"
    and ".vel" values of a real robot to the policy as state.
  * set_target(hole, bin): thread-safe, changes the numbers from the next frame on.
  * The 6 numbers are removed again before anything goes to the motors.
  * Listeners: the program gets every observation (joints, gripper, pictures)
    without opening the cameras a second time.

Replaces v1's monkeypatching of LeRobot's SO-101 class (one rollout process per pick).
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from lerobot.robots.config import RobotConfig
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

log = logging.getLogger(__name__)

DEFAULT_HOLES = ["top left", "top right", "bottom left", "bottom right"]
TARGET_PREFIX = "target_"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def target_names(holes: List[str], n_bins: int, mode: str = "hole") -> List[str]:
    """Same names and order as robot/body/target.py (the training data)."""
    if mode == "point":
        return ([f"{TARGET_PREFIX}{k}.pos" for k in ("x", "y", "lie_c", "lie_s")]
                + [f"{TARGET_PREFIX}bin_{b}.pos" for b in range(1, n_bins + 1)])
    return ([f"{TARGET_PREFIX}{slug(h)}.pos" for h in holes]
            + [f"{TARGET_PREFIX}bin_{b}.pos" for b in range(1, n_bins + 1)])


def _spot(label: str):
    m = re.match(r"^spot:(-?\d+),(-?\d+)(?:,(-?\d+(?:\.\d+)?))?$", str(label or "").strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), (float(m.group(3)) if m.group(3) is not None else None)


# =================================================================== config ===
@RobotConfig.register_subclass("so101_target")
@dataclass
class SO101TargetConfig(SOFollowerRobotConfig):
    # Hole names in the SAME order as in training (config.yaml scene.holes).
    holes: List[str] = field(default_factory=lambda: list(DEFAULT_HOLES))
    n_bins: int = 2
    # "hole": 4 hole numbers + bins (the first models). "point": WHERE the pill is (x, y in the
    # overhead picture, 0..1) + how it lies + the bin (robot/body/target.py, pick from anywhere).
    target_mode: str = "hole"
    # point mode: the hole centres in overhead-picture pixels, so "top left" still works
    hole_points: Dict[str, List[float]] = field(default_factory=dict)
    image_size: List[int] = field(default_factory=lambda: [640, 480])


@RobotConfig.register_subclass("so101_target_mock")
@dataclass
class SO101TargetMockConfig(SO101TargetConfig):
    port: str = "MOCK"
    # .npz file with arrays "camera1" and "camera2" (N x H x W x 3, uint8, RGB).
    # Empty = plain grey pictures.  python main.py make-mock-frames writes one.
    frames_file: str = ""
    camera_names: List[str] = field(default_factory=lambda: ["camera1", "camera2"])
    width: int = 640
    height: int = 480
    # How fast the pretend motors follow a command: time constant in seconds
    # (after 3 x this time the joint has covered 95 % of the way).
    follow_tau_s: float = 0.10
    # Rest pose of the pretend arm (mean first frame of the 48 recorded episodes).
    rest: List[float] = field(default_factory=lambda: [-6.0, 0.9, -0.3, 77.8, -97.0, 2.6])
    # Test option: the pretend motors ignore commands ("the arm does not move").
    frozen: bool = False


# ==================================================================== robot ===
class SO101Target(SOFollower):
    """SO-101 follower + target numbers. `name` stays "so_follower" so the existing
    calibration file is used (no new calibration)."""

    config_class = SO101TargetConfig

    def __init__(self, config: SO101TargetConfig):
        super().__init__(config)
        self.config = config
        self._target_lock = threading.Lock()
        self.target_mode = str(getattr(config, "target_mode", "hole") or "hole")
        self._target_names = target_names(list(config.holes), int(config.n_bins), self.target_mode)
        self._target: Dict[str, float] = {n: 0.0 for n in self._target_names}
        self._listeners: List[Callable[[Dict[str, Any], float], None]] = []
        self._last_obs: Optional[Dict[str, Any]] = None
        self._last_obs_time = 0.0
        self.last_action: Optional[Dict[str, Any]] = None   # last command sent to the motors (for traces)
        self.target_label = ""
        # Picture patch for the POLICY only (3 Dec): every recording started with EMPTY bins and
        # ended with the pill in a bin, so the models learned "pill in a bin + arm at rest = done"
        # (ACT started in 2 of 16 frames with a pill in a bin, 16 of 16 without). While the arm
        # is at rest the policy sees the bins as they look empty. The robot's eyes are not
        # affected (they read latest_frame, not the observation).
        self._patch: Optional[Dict[str, Any]] = None
        self._patch_on = False
        # 7 Dec: every recording had ONE pill on the table (the target). With 4 pills in the holder
        # the predicted grasp was off by > 2 degrees of pan more often (offline 5 -> 8 of 24) and on
        # the arm the gripper closed beside the pill. The OTHER pills (other holes, the table) are
        # shown as the empty table from rest until the arm is home again: the model sees what it saw
        # in training. Independent of the bin patch (that one ends at the release).
        self._others: List[tuple] = []
        self._others_on = False

    # ----------------------------------------------------------- features --
    @property
    def observation_features(self) -> Dict[str, Any]:  # type: ignore[override]
        # joints first, then the 6 target numbers (= training order), then cameras
        return {**self._motors_ft, **{n: float for n in self._target_names}, **self._cameras_ft}

    # ------------------------------------------------------------- target --
    def set_target(self, hole: str, bin_: int) -> Dict[str, float]:
        """Choose the hole (or, point mode: 'spot:x,y[,angle]') and the bin. From the next observation on."""
        if self.target_mode == "point":
            return self._set_point(hole, bin_)
        holes = list(self.config.holes)
        key = slug(hole)
        if key not in [slug(h) for h in holes]:
            raise ValueError(f"Unknown hole '{hole}'. Known: {holes}")
        if not 1 <= int(bin_) <= int(self.config.n_bins):
            raise ValueError(f"Bin must be 1..{self.config.n_bins}, got {bin_}")
        new = {n: 0.0 for n in self._target_names}
        new[f"{TARGET_PREFIX}{key}.pos"] = 1.0
        new[f"{TARGET_PREFIX}bin_{int(bin_)}.pos"] = 1.0
        with self._target_lock:
            self._target = new
            self.target_label = f"{hole} -> bin {int(bin_)}"
        return dict(new)

    def _set_point(self, where: str, bin_: int) -> Dict[str, float]:
        import math
        if not 1 <= int(bin_) <= int(self.config.n_bins):
            raise ValueError(f"Bin must be 1..{self.config.n_bins}, got {bin_}")
        spot = _spot(where)
        if spot is None:
            pts = {slug(k): v for k, v in (getattr(self.config, "hole_points", {}) or {}).items()}
            if slug(where) not in pts:
                raise ValueError(f"Unknown place '{where}': not a hole with a known position, not 'spot:x,y'")
            x, y = pts[slug(where)][:2]
            spot = (x, y, None)                        # a pill in a hole stands upright
        x, y, angle = spot
        w, h = (list(getattr(self.config, "image_size", [640, 480])) + [640, 480])[:2]
        c = s = 0.0
        if angle is not None:
            c, s = math.cos(math.radians(2 * angle)), math.sin(math.radians(2 * angle))
        vals = [round(float(x) / w, 4), round(float(y) / h, 4), round(c, 4), round(s, 4)]
        vals += [1.0 if b == int(bin_) else 0.0 for b in range(1, int(self.config.n_bins) + 1)]
        new = dict(zip(self._target_names, vals))
        with self._target_lock:
            self._target = new
            self.target_label = f"{where} -> bin {int(bin_)}"
        return dict(new)

    def clear_target(self) -> None:
        with self._target_lock:
            self._target = {n: 0.0 for n in self._target_names}
            self.target_label = ""

    def get_target(self) -> Dict[str, float]:
        with self._target_lock:
            return dict(self._target)

    # ------------------------------------------------------ picture patch --
    def set_patch(self, camera: str, boxes: List[List[int]], reference: Any) -> None:
        """reference: RGB picture of the empty table; boxes: [x1, y1, x2, y2] areas to replace."""
        self._patch = {"camera": camera, "boxes": [[int(v) for v in b] for b in boxes], "ref": reference}

    def set_patch_discs(self, discs) -> None:
        """[(x, y, r)]: replace only these discs (the pills lying in the bins); None = the whole boxes."""
        if self._patch is not None:
            self._patch["discs"] = None if discs is None else [(int(x), int(y), int(r)) for x, y, r in discs]

    def show_empty_bins(self, on: bool, discs_only: bool = False) -> None:
        """on: the policy sees the bins empty. discs_only: only the pill discs are replaced (the arm
        over the bins stays visible); else the whole bin boxes."""
        self._patch_on = bool(on) and self._patch is not None
        if self._patch is not None:
            self._patch["discs_only"] = bool(discs_only)

    def set_patch_others(self, discs) -> None:
        """[(x, y, r)]: the pills that are NOT the target (other holes, on the table). Shown as the
        empty table while show_others(True)."""
        self._others = [(int(x), int(y), int(r)) for x, y, r in (discs or [])]

    def show_others(self, on: bool) -> None:
        self._others_on = bool(on) and self._patch is not None and bool(self._others)

    @staticmethod
    def _discs_mask(h: int, w: int, discs):
        import numpy as np
        yy, xx = np.ogrid[:h, :w]
        mask = np.zeros((h, w), bool)
        for x, y, r in discs:
            mask |= (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        return mask

    def _apply_patch(self, obs: Dict[str, Any]) -> None:
        p = self._patch
        img = obs.get(p["camera"]) if p else None
        if img is None or not hasattr(img, "shape"):
            return
        ref = p["ref"]
        if ref.shape != img.shape:
            import cv2
            ref = p["ref"] = cv2.resize(ref, (img.shape[1], img.shape[0]))
        out = img.copy()
        h, w = img.shape[:2]
        if getattr(self, "_others_on", False) and getattr(self, "_others", None):
            mask = self._discs_mask(h, w, self._others)
            out[mask] = ref[mask]
        if self._patch_on:
            discs = p.get("discs") if p.get("discs_only") else None
            if discs is not None:
                if discs:
                    mask = self._discs_mask(h, w, discs)
                    out[mask] = ref[mask]
            else:
                for x1, y1, x2, y2 in p["boxes"]:
                    xa, xb = max(0, min(x1, x2)), min(w, max(x1, x2))
                    ya, yb = max(0, min(y1, y2)), min(h, max(y1, y2))
                    out[ya:yb, xa:xb] = ref[ya:yb, xa:xb]
        obs[p["camera"]] = out

    # ---------------------------------------------------------- listeners --
    def add_listener(self, fn: Callable[[Dict[str, Any], float], None]) -> None:
        """fn(observation, time) is called after every observation (control thread: be quick)."""
        self._listeners.append(fn)

    def remove_listener(self, fn: Callable) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def last_observation(self) -> tuple:
        """(observation, monotonic time) of the newest observation, or (None, 0)."""
        return self._last_obs, self._last_obs_time

    def latest_frame(self, name: str):
        """Newest picture of one camera (RGB, H x W x 3), also while the arm is idle.

        LeRobot's camera keeps reading in its own thread, so this never opens the
        camera a second time (on Windows a camera can only be opened once).
        """
        return self.cameras[name].read_latest()

    # ------------------------------------------------------ obs / action --
    def _read_observation(self) -> Dict[str, Any]:
        return SOFollower.get_observation(self)

    def _write_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        return SOFollower.send_action(self, action)

    def get_observation(self) -> Dict[str, Any]:  # type: ignore[override]
        obs = self._read_observation()
        if self._patch_on or getattr(self, "_others_on", False):
            try:
                self._apply_patch(obs)
            except Exception:  # noqa: BLE001 - never stop the arm loop for a picture
                log.exception("picture patch failed")
        with self._target_lock:
            obs.update(self._target)
        now = time.monotonic()
        self._last_obs, self._last_obs_time = obs, now
        for fn in list(self._listeners):
            try:
                fn(obs, now)
            except Exception:  # noqa: BLE001 - a broken listener must never stop the arm loop
                log.exception("Observation listener failed")
        return obs

    def send_action(self, action: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
        clean = {k: v for k, v in action.items() if not k.startswith(TARGET_PREFIX)}
        self.last_action = clean
        return self._write_action(clean)


# ============================================================ mock (desk) ===
class SO101TargetMock(SO101Target):
    """No hardware. Pretend motors + recorded (or grey) camera pictures."""

    config_class = SO101TargetMockConfig

    def __init__(self, config: SO101TargetMockConfig):
        cams = dict(config.cameras)
        config.cameras = {}                       # no real cameras are created
        super().__init__(config)
        config.cameras = cams
        self.config = config
        self._connected = False
        self._joints = [float(v) for v in config.rest]
        self._goal = list(self._joints)
        self._frames: Dict[str, Any] = {}
        self._frame_t0 = 0.0
        self._t_last = time.monotonic()
        self.actions_sent = 0

    def _advance(self) -> None:
        """Move the pretend joints toward their goal for the time that passed."""
        import math
        now = time.monotonic()
        dt, self._t_last = now - self._t_last, now
        if self.config.frozen or dt <= 0:
            return
        a = 1.0 - math.exp(-dt / max(1e-3, float(self.config.follow_tau_s)))
        self._joints = [j + a * (g - j) for j, g in zip(self._joints, self._goal)]

    @property
    def _cameras_ft(self) -> Dict[str, tuple]:
        return {n: (int(self.config.height), int(self.config.width), 3) for n in self.config.camera_names}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        import numpy as np
        self._frames = {}
        path = str(self.config.frames_file or "").strip()
        if path:
            data = np.load(path)
            self._frames = {n: data[n] for n in self.config.camera_names if n in data}
        for n in self.config.camera_names:
            if n not in self._frames:
                self._frames[n] = np.full((1, int(self.config.height), int(self.config.width), 3), 128, np.uint8)
        self._frame_t0 = time.monotonic()
        self._connected = True
        log.info("Mock SO-101 connected (%s)", "recorded pictures" if path else "grey pictures")

    def configure(self) -> None:
        pass

    def disconnect(self) -> None:
        self._connected = False

    def calibrate(self) -> None:
        pass

    def _read_observation(self) -> Dict[str, Any]:
        if not self._connected:
            raise ConnectionError("mock robot not connected")
        self._advance()
        obs: Dict[str, Any] = {f"{m}.pos": v for m, v in zip(self.bus.motors, self._joints)}
        i = int((time.monotonic() - self._frame_t0) * 30)
        for n, frames in self._frames.items():
            obs[n] = frames[i % len(frames)]
        return obs

    def latest_frame(self, name: str):
        frames = self._frames[name]
        return frames[int((time.monotonic() - self._frame_t0) * 30) % len(frames)]

    def _write_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        if not self._connected:
            raise ConnectionError("mock robot not connected")
        self._advance()
        motors = list(self.bus.motors)
        for i, m in enumerate(motors):
            k = f"{m}.pos"
            if k in action:
                self._goal[i] = float(action[k])
        self.actions_sent += 1
        return {f"{m}.pos": self._goal[i] for i, m in enumerate(motors)}
