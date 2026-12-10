"""Live eyes (Phase 3): one camera owner, continuous detection, scene events, live window.

    frames  ->  LivePerception  ->  scene (smoothed)  ->  agent (Eyes.live)
                     |                                ->  LiveView (window, ~15 fps)
                     +-> scene events  ->  Announcer  ->  "I can see a red pill in the top left hole now."

* Frames come from ONE owner: the robot's own cameras (v2 runtime), or one camera
  reader thread (python main.py live), or the simulated table (chat --sim).
  Nothing here opens camera 0 a second time (on Windows that fails).
* OpenCV runs on every frame (a few ms). A hole changes only after it looked the
  same in `stable_frames` frames in a row (no flicker).
* Detection pauses while the arm is busy or something covers the holder (the
  middle of the holder looks different from the empty picture: a hand, the arm).
* The VLM is never run here. The agent asks it on demand (perception.Eyes.look).
"""
from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from robot.senses.perception import Hole, Scene, Spot, _join

log = logging.getLogger(__name__)


def live_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    defaults = {"enabled": True, "window": True, "view_fps": 15, "detect_hz": 10, "stable_frames": 8,
                "color_share": 0.7, "cover_diff": 25, "after_move_quiet_s": 3.0, "announce": True,
                "announce_delay_s": 3.0, "announce_gone": False, "announce_gap_s": 8.0, "wrist": False, "zoom": 3, "sim_move_s": 3.0,
                "window_backend": "auto"}
    return {**defaults, **dict(cfg.get("live") or {})}


# ================================================================= frames ===
class RobotFrames:
    """Pictures from the robot's own cameras (the v2 runtime owns them)."""

    def __init__(self, cfg: Dict[str, Any], runtime: Any) -> None:
        cams = cfg.get("cameras") or {}
        self.names = {"overhead": str(cams.get("overhead_name", "camera1")),
                      "wrist": str(cams.get("wrist_name", "camera2"))}
        self.runtime = runtime

    def get(self, kind: str = "overhead"):
        import cv2
        robot = getattr(self.runtime, "robot", None)
        if robot is None:
            return None
        try:
            return cv2.cvtColor(robot.latest_frame(self.names[kind]), cv2.COLOR_RGB2BGR)
        except Exception:  # noqa: BLE001 - camera not there, frame too old: just no picture now
            return None


class CameraFrames:
    """The ONE reader of the cameras when no robot runs (python main.py live)."""

    def __init__(self, indices: Dict[str, int], width: int = 640, height: int = 480) -> None:
        self.indices, self.size = dict(indices), (int(width), int(height))
        self._frames: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self.errors: Dict[str, str] = {}

    def start(self) -> "CameraFrames":
        for kind, index in self.indices.items():
            t = threading.Thread(target=self._loop, args=(kind, int(index)), name=f"camera-{kind}", daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def _loop(self, kind: str, index: int) -> None:
        import sys

        import cv2
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
        if not cap.isOpened():
            self.errors[kind] = f"camera {index} could not be opened (used by another program?)"
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if ok:
                    with self._lock:
                        self._frames[kind] = frame
                else:
                    time.sleep(0.05)
        finally:
            cap.release()

    def get(self, kind: str = "overhead"):
        with self._lock:
            f = self._frames.get(kind)
        return None if f is None else f.copy()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2)


SIM_BGR = {"red": (40, 40, 210), "blue": (190, 90, 30), "green": (60, 160, 40), "black": (25, 25, 25),
           "yellow": (30, 200, 230), "orange": (20, 120, 240), "purple": (150, 40, 120),
           "pink": (170, 120, 240), "white": (245, 245, 245)}


class SimTable:
    """A pretend table drawn as a camera picture, so the REAL detection code runs at the desk.

    Same interface as agent.SimEyes for SimArm: .layout (hole -> colour, "" = empty), .bins.
    """

    def __init__(self, holes: List[str], layout: Dict[str, str], size: Tuple[int, int] = (640, 480),
                 noise: float = 2.0, seed: int = 0) -> None:
        import numpy as np
        self.hole_names = list(holes)
        self.layout = {h: layout.get(h, "") for h in self.hole_names}
        self.bins: Dict[int, List[str]] = {}
        self.loose: List[Tuple[str, int, int]] = []      # pills lying on the table: (colour, x, y)
        self.size = size
        self.noise = float(noise)
        self.rng = np.random.default_rng(seed)
        self.arm_over = False             # the pretend arm covers the holder
        cx, cy, d = 470, 215, 50
        pos = [(cx - d // 2, cy - d // 2), (cx + d // 2, cy - d // 2), (cx - d // 2, cy + d // 2),
               (cx + d // 2, cy + d // 2)]
        self.hole_xy = {h: list(pos[i % 4]) for i, h in enumerate(self.hole_names)}
        self.bin_box = {1: [90, 150, 200, 250], 2: [90, 270, 200, 370]}
        self._lock = threading.Lock()

    # -- table changes (also used by "!put red top left" in chat --sim) --
    def put(self, color: str, hole: str) -> None:
        with self._lock:
            self.layout[hole] = color

    def take(self, hole: str) -> None:
        with self._lock:
            self.layout[hole] = ""

    FREE_SPOTS = [(300, 330), (250, 400), (360, 250), (320, 160), (230, 300), (380, 420)]

    def drop(self, color: str) -> None:
        """A pill lying on the table (the arm cannot pick it)."""
        with self._lock:
            used = {(x, y) for _, x, y in self.loose}
            x, y = next((p for p in self.FREE_SPOTS if p not in used), (300, 330))
            self.loose.append((color, x, y))

    def to_bin(self, color: str, number: int) -> None:
        with self._lock:
            self.bins.setdefault(int(number), []).append(color)

    def clear_outside(self) -> None:
        with self._lock:
            self.loose.clear()
            self.bins.clear()

    def scene_map(self, cfg: Dict[str, Any]):
        from robot.senses.perception import SceneMap
        return SceneMap.from_points(cfg, self.hole_xy, self.bin_box)

    # -- drawing --
    def render(self, empty: bool = False, noise: bool = True):
        import cv2
        import numpy as np
        w, h = self.size
        img = np.full((h, w, 3), (175, 190, 195), np.uint8)               # cream table
        cv2.rectangle(img, (405, 150), (535, 280), (238, 240, 240), -1)    # white holder
        with self._lock:
            layout, bins, arm = dict(self.layout), {k: list(v) for k, v in self.bins.items()}, self.arm_over
            loose = list(self.loose)
        for hname, (x, y) in self.hole_xy.items():
            cv2.circle(img, (x, y), 11, (214, 218, 218), -1)               # empty dent
            color = "" if empty else layout.get(hname, "")
            if color:
                cv2.circle(img, (x - 2, y - 3), 10, SIM_BGR.get(color, (128, 128, 128)), -1)
        for n, (x1, y1, x2, y2) in self.bin_box.items():
            cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 30), -1)
            if not empty:
                for i, c in enumerate(bins.get(n, [])):
                    if c:
                        cv2.circle(img, (x1 + 20 + (i % 4) * 22, y1 + 25 + (i // 4) * 22), 8,
                                   SIM_BGR.get(c, (128, 128, 128)), -1)
        if not empty:
            for c, x, y in loose:
                cv2.ellipse(img, (x, y), (11, 6), 30, 0, 360, SIM_BGR.get(c, (128, 128, 128)), -1)
        if arm and not empty:
            cv2.rectangle(img, (430, 60), (500, 240), (35, 35, 35), -1)    # the gripper over the holder
        if noise and self.noise > 0:
            n = self.rng.normal(0, self.noise, img.shape)
            img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
        return img

    def reference(self):
        return self.render(empty=True, noise=False)

    def get(self, kind: str = "overhead"):
        return self.render() if kind == "overhead" else None


# =========================================================== perception ===
@dataclass
class SceneEvent:
    kind: str                      # added | removed | color_changed | holder_empty | seen | gone
    hole: str = ""                 # the hole; for seen / gone: where ("bin 1", "table")
    color: Optional[str] = None    # the colour now (added, color_changed) or before (removed)
    old: Optional[str] = None
    t: float = 0.0
    by_robot: bool = False         # right after an arm move: most likely the robot did it

    def text(self) -> str:
        if self.kind == "added":
            return f"{self.color or 'a'} pill added in the {self.hole} hole"
        if self.kind == "removed":
            return f"{self.color or 'the'} pill removed from the {self.hole} hole"
        if self.kind == "color_changed":
            return f"the pill in the {self.hole} hole is now {self.color} (was {self.old})"
        if self.kind in ("seen", "gone"):
            place = f"in {self.hole}" if self.hole.startswith("bin") else "on the table"
            return f"{self.color} pill {'seen' if self.kind == 'seen' else 'no longer'} {place}"
        return "the pill holder is empty"


@dataclass
class _HoleState:
    occupied: Optional[bool] = None     # None = not known yet
    color: Optional[str] = None
    uncertain: bool = False
    diff: float = 0.0
    window: Any = field(default_factory=collections.deque)   # (t, occupied, colour, uncertain, diff)


class LivePerception:
    """Continuous OpenCV detection on the live pictures, with smoothing and events."""

    def __init__(self, eyes: Any, frames: Any, cfg: Dict[str, Any],
                 busy: Optional[Callable[[], bool]] = None) -> None:
        self.eyes, self.frames = eyes, frames
        lc = live_cfg(cfg)
        self.n = max(1, int(lc["stable_frames"]))
        self.color_share = float(lc["color_share"])
        self.cover_diff = float(lc["cover_diff"])
        self.quiet_s = float(lc["after_move_quiet_s"])
        self.hz = max(1.0, float(lc["detect_hz"]))
        self.busy = busy or (lambda: False)
        self.holes: Dict[str, _HoleState] = {h: _HoleState(window=collections.deque(maxlen=self.n))
                                              for h in eyes.map.holes}
        self.bins: Dict[int, Dict[str, int]] = {}     # median over the last calm pictures
        self._bin_hist: collections.deque = collections.deque(maxlen=self.n)
        # pills outside the holder (bins, table): counted per (where, colour); a count changes
        # only after it was the same in `stable_frames` pictures in a row, like the holes
        self.spots: List[Spot] = []
        self.spot_count: Optional[Dict[Tuple[str, str], int]] = None     # None = not known yet
        self._spot_hist: collections.deque = collections.deque(maxlen=self.n)
        self._find_spots = getattr(eyes, "find_spots", None)
        self.paused = ""                 # "" = watching, else why not ("arm busy", "holder covered", ...)
        self.last_busy = -1e9            # time.monotonic() when the arm was last busy
        self.frames_seen = 0
        self.fps = 0.0
        self.cover = 0.0
        self._last_img = None
        self._listeners: List[Callable[[SceneEvent], None]] = []
        # 8 Dec: a person's hand (robot/senses/hands_watch.py) - looked for in EVERY picture, also
        # while the arm moves (that is when a hand in the way matters). Pointing is kept ~10 s.
        self.hand_watch = None
        try:
            from robot.senses.hands_watch import HandWatch
            hw = HandWatch(cfg, eyes)
            self.hand_watch = hw if hw.enabled and hasattr(eyes, "reference") else None
        except Exception:  # noqa: BLE001
            log.exception("hand watch not available")
        self.hand = None                                  # the last HandSeen (or None)
        self.pointing: collections.deque = collections.deque(maxlen=120)   # (t, key, x, y)
        self._hand_listeners: List[Callable[[Any, float], None]] = []
        # 10 Dec: the camera had moved since setup-scene - align the map to the picture on the first
        # picture and then every align_every_s while the arm rests and no hand is in view
        self.align_every_s = float(lc.get("align_every_s", 30.0))
        self._next_align = 0.0
        self.on_align: Optional[Callable[[Dict[str, Any]], None]] = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.events: List[SceneEvent] = []       # history (also for tests)

    # -- wiring --
    def add_listener(self, fn: Callable[[SceneEvent], None]) -> None:
        self._listeners.append(fn)

    def add_hand_listener(self, fn: Callable[[Any, float], None]) -> None:
        """fn(hand or None, time) after every picture (robot/body/hand_guard.py)."""
        self._hand_listeners.append(fn)

    # -- hands --
    def _hand_step(self, img, now: float) -> None:
        if self.hand_watch is None:
            return
        try:
            hand = self.hand_watch.detect(img)
        except Exception:  # noqa: BLE001
            log.exception("hand detection failed")
            hand = None
        key = None
        if hand is not None:
            key = self.hand_watch.pointed(hand, self.point_targets())
        with self._cond:
            self.hand = hand
            if key is not None:
                x, y = next(((tx, ty) for k, tx, ty in self.point_targets() if k == key), (-1, -1))
                self.pointing.append((now, key, x, y))
        for fn in list(self._hand_listeners):
            try:
                fn(hand, now)
            except Exception:  # noqa: BLE001
                log.exception("hand listener failed")

    def point_targets(self) -> List[Tuple[str, int, int]]:
        """What a finger can point at: occupied holes (by name), pills elsewhere ("spot:x,y"), bins."""
        out: List[Tuple[str, int, int]] = []
        m = self.eyes.map
        for name, st in self.holes.items():
            if st.occupied and name in m.holes:
                x, y = m.holes[name]
                out.append((name, int(x), int(y)))
        for sp in list(self.spots):
            if not sp.where.startswith("bin"):
                out.append((f"spot:{sp.x},{sp.y}", int(sp.x), int(sp.y)))
        for n, (x1, y1, x2, y2) in m.bins.items():
            out.append((f"bin {n}", int((x1 + x2) / 2), int((y1 + y2) / 2)))
        return out

    def pointed_between(self, t0: float, t1: float) -> Optional[Tuple[str, int, int]]:
        """What the person pointed at between t0 and t1 (monotonic): the target seen most often
        (at least 2 pictures, ~0.2 s), or None."""
        with self._cond:
            hits = [(k, x, y) for t, k, x, y in self.pointing if t0 <= t <= t1]
        if not hits:
            return None
        counts = collections.Counter(k for k, _, _ in hits)
        key, n = counts.most_common(1)[0]
        if n < 2:
            return None
        return next(h for h in reversed(hits) if h[0] == key)

    def start(self) -> "LivePerception":
        self._thread = threading.Thread(target=self._loop, name="live-perception", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        period = 1.0 / self.hz
        t_fps, n_fps = time.monotonic(), 0
        while not self._stop.is_set():
            t0 = time.monotonic()           # stamp BEFORE reading: the picture is not newer than this
            img = None
            try:
                img = self.frames.get("overhead")
            except Exception:  # noqa: BLE001
                log.exception("frame source failed")
            if img is None:
                with self._cond:
                    self.paused = "no camera picture"
            else:
                try:
                    self.step(img, t0)
                    n_fps += 1
                except Exception:  # noqa: BLE001 - never let the eyes die
                    log.exception("live detection failed on one frame")
            now = time.monotonic()
            if now - t_fps >= 2.0:
                self.fps, t_fps, n_fps = n_fps / (now - t_fps), now, 0
            self._stop.wait(max(0.0, period - (now - t0)))

    # -- one frame (called by the thread; tests call it directly) --
    def _align_step(self, img, now: float) -> None:
        if (self.align_every_s <= 0 or now < self._next_align or not hasattr(self.eyes, "align")
                or self.busy() or self.hand is not None):
            return
        self._next_align = now + self.align_every_s
        try:
            info = self.eyes.align(img)
        except Exception:  # noqa: BLE001
            log.exception("aligning the scene failed")
            return
        if info.get("changed"):
            with self._cond:                      # the holes moved: count them again from here
                for st in self.holes.values():
                    st.window.clear()
                self._bin_hist.clear()
                self._spot_hist.clear()
            log.info("Scene aligned to the camera: %s", info)
        if (info.get("changed") or not info.get("ok")) and self.on_align is not None:
            try:
                self.on_align(info)
            except Exception:  # noqa: BLE001
                log.exception("on_align failed")

    def step(self, img, now: float) -> List[SceneEvent]:
        self._hand_step(img, now)
        self._align_step(img, now)
        holes, bins, cover = self.eyes.measure(img)
        new_events: List[SceneEvent] = []
        spots: Optional[List[Spot]] = None
        if self._find_spots is not None and not self.busy():
            try:
                spots = self._find_spots(img)
            except Exception:  # noqa: BLE001
                log.exception("whole-table search failed")
        with self._cond:
            self._last_img = img
            self.frames_seen += 1
            self.cover = cover
            why = ""
            if self.busy():
                why = "arm busy"
            elif self.cover_diff > 0 and cover > self.cover_diff:
                why = "holder covered"
            if why:
                if why == "arm busy":
                    self.last_busy = now
                self.paused = why
                self._bin_hist.clear()
                self._spot_hist.clear()
                for st in self.holes.values():
                    st.window.clear()            # start counting again after the pause
                self._cond.notify_all()
                return []
            self.paused = ""
            # One picture can catch a shadow or a reflection: use the median of the last ones.
            self._bin_hist.append(bins)
            self.bins = {b: {c: sorted(h.get(b, {}).get(c, 0) for h in self._bin_hist)
                             [len(self._bin_hist) // 2]
                             for c in {c for h in self._bin_hist for c in h.get(b, {})}}
                         for b in bins}
            by_robot = now - self.last_busy < self.quiet_s
            if spots is not None:
                new_events += self._spots_step(spots, now, by_robot)
            was_any = any(st.occupied for st in self.holes.values())
            for h in holes:
                st = self.holes[h.name]
                st.window.append((now, h.occupied, h.color, h.uncertain, h.diff))
                st.diff = h.diff
                if len(st.window) < self.n:
                    continue
                occ = [w[1] for w in st.window]
                if all(occ) or not any(occ):
                    o = occ[0]
                    colors = collections.Counter(w[2] for w in st.window if w[1])
                    color, cnt = colors.most_common(1)[0] if colors else (None, 0)
                    unsure = sum(1 for w in st.window if w[3]) > self.n // 2
                    if st.occupied is None:                      # first look: no event
                        st.occupied, st.color, st.uncertain = o, (color if o else None), unsure
                    elif o != st.occupied:
                        ev = SceneEvent("added" if o else "removed", h.name,
                                        color if o else st.color, None, now, by_robot)
                        st.occupied, st.color, st.uncertain = o, (color if o else None), unsure
                        new_events.append(ev)
                    elif o and color != st.color and cnt >= self.color_share * self.n:
                        new_events.append(SceneEvent("color_changed", h.name, color, st.color, now, by_robot))
                        st.color, st.uncertain = color, unsure
                    elif o:
                        st.uncertain = unsure
            known = all(st.occupied is not None for st in self.holes.values())
            if new_events and was_any and known and not any(st.occupied for st in self.holes.values()):
                new_events.append(SceneEvent("holder_empty", t=now, by_robot=by_robot))
            self.events.extend(new_events)
            self._cond.notify_all()
        for ev in new_events:
            for fn in list(self._listeners):
                try:
                    fn(ev)
                except Exception:  # noqa: BLE001
                    log.exception("scene listener failed")
        return new_events

    def _spots_step(self, spots: List[Spot], now: float, by_robot: bool) -> List[SceneEvent]:
        """Smooth the pills outside the holder (called with the lock held)."""
        self._spot_hist.append(spots)
        if len(self._spot_hist) < self.n:
            return []
        frames = [collections.Counter(s.key() for s in fr) for fr in self._spot_hist]
        keys = set().union(*frames) | set(self.spot_count or {})
        events: List[SceneEvent] = []
        first = self.spot_count is None
        count = dict(self.spot_count or {})
        for k in sorted(keys):
            vals = [f.get(k, 0) for f in frames]
            if first:                                    # first look: the median, no event
                count[k] = sorted(vals)[len(vals) // 2]
                continue
            if any(v != vals[0] for v in vals) or vals[0] == count.get(k, 0):
                continue                                 # not calm yet, or nothing new
            old, new = count.get(k, 0), vals[0]
            count[k] = new
            events.append(SceneEvent("seen" if new > old else "gone", k[0], k[1], None, now, by_robot))
        self.spot_count = {k: v for k, v in count.items() if v > 0}
        # the pills to show: for each (where, colour) the newest picture that has exactly that many
        shown: List[Spot] = []
        for k, c in self.spot_count.items():
            pick = next((fr for fr in reversed(self._spot_hist) if sum(1 for s in fr if s.key() == k) == c),
                        self._spot_hist[-1])
            shown += [s for s in pick if s.key() == k][:c]
        self.spots = sorted(shown, key=lambda s: (s.where, s.color, s.y, s.x))
        return events

    # -- reading --
    def ready(self) -> bool:
        with self._cond:
            return all(st.occupied is not None for st in self.holes.values())

    FRAME_LAG_S = 0.1          # a camera picture can be this old when it is read

    def _fresh(self, after: float) -> bool:
        """Every hole: a full window of pictures taken after `after`, all agreeing (= stable)."""
        def ok(st: _HoleState) -> bool:
            if len(st.window) < self.n or st.window[0][0] < after + self.FRAME_LAG_S:
                return False
            occ = [w[1] for w in st.window]
            return all(occ) or not any(occ)
        return all(ok(st) for st in self.holes.values())

    def scene(self, fresh_after: Optional[float] = None, timeout: float = 4.0) -> Scene:
        """The smoothed scene. fresh_after: wait (up to timeout) for pictures newer than that time."""
        with self._cond:
            if fresh_after is not None:
                self._cond.wait_for(lambda: self._fresh(fresh_after) or self._stop.is_set(), timeout=timeout)
            elif not all(st.occupied is not None for st in self.holes.values()):
                self._cond.wait_for(lambda: all(st.occupied is not None for st in self.holes.values())
                                    or self._stop.is_set(), timeout=timeout)
            out = Scene(bins={k: dict(v) for k, v in self.bins.items()}, spots=list(self.spots),
                        spots_known=self.spot_count is not None)
            for name, st in self.holes.items():
                if st.occupied is None:          # never seen calm: use the newest raw reading, flagged
                    last = st.window[-1] if st.window else None
                    occ = bool(last and last[1])
                    out.holes.append(Hole(name=name, occupied=occ, color=last[2] if occ else None,
                                          cv_color=last[2] if occ else None, uncertain=occ, diff=st.diff))
                else:
                    out.holes.append(Hole(name=name, occupied=st.occupied, color=st.color, cv_color=st.color,
                                          uncertain=st.uncertain, diff=st.diff))
            return out

    def last_frame(self):
        with self._cond:
            return self._last_img

    def status(self) -> Dict[str, Any]:
        with self._cond:
            hand = self.hand
            return {"hand": None if hand is None else {"box": list(hand.box), "tip": list(hand.tip),
                                                     "in_holder": hand.in_holder, "pointing": hand.pointing},
                    "align": dict(getattr(self.eyes, "align_info", {}) or {}),
                    "paused": self.paused, "fps": round(self.fps, 1), "ready": all(
                st.occupied is not None for st in self.holes.values()), "cover": round(self.cover, 1),
                "whole_table": self._find_spots is not None}


# ============================================================ announcer ===
def describe_change(before: Dict[str, Optional[str]], after: Dict[str, Optional[str]],
                    unsure: Optional[Dict[str, bool]] = None) -> str:
    """One short spoken sentence for what changed on the holder (empty string = nothing)."""
    unsure = unsure or {}
    added, gone, changed = [], [], []
    for hole, now in after.items():
        was = before.get(hole)
        if was is None and now is not None:
            added.append(hole)
        elif was is not None and now is None:
            gone.append(hole)
        elif was is not None and now is not None and was != now:
            changed.append(hole)

    def pill(hole: str, color: Optional[str], article: str = "a") -> str:
        # white/grey on the white holder is never sure: it is announced as "a pill" when it
        # comes, so it must not become "the white pill" when it goes
        if not color or color in ("?", "white", "grey") or unsure.get(hole):
            return f"{article} pill" + (" (I am not sure about its colour)" if article == "a" else "")
        return f"{article} {color} pill"

    parts = []
    if added:
        parts.append("I can see " + _join([f"{pill(h, after[h])} in the {h} hole" for h in added]) + " now.")
    if gone:
        if all(v is None for v in after.values()):
            parts.append("The pill holder is empty now.")
        else:
            things = _join([f"{pill(h, before[h], 'the')} in the {h} hole" for h in gone])
            parts.append(things[0].upper() + things[1:] + (" is" if len(gone) == 1 else " are") + " gone.")
    for h in changed:
        parts.append(f"The pill in the {h} hole is {after[h]} now.")
    return " ".join(parts)


def describe_spot_change(before: Dict[Tuple[str, str], int], after: Dict[Tuple[str, str], int],
                         places: Optional[Dict[Tuple[str, str], str]] = None, gone_too: bool = True) -> str:
    """One short sentence for pills that appeared or went OUTSIDE the holder (bins, table).
    places: (where, colour) -> 'on the table near bin 2' (from the newest picture)."""
    places = places or {}

    def place(k: Tuple[str, str]) -> str:
        return places.get(k) or (f"in {k[0]}" if k[0].startswith("bin") else "on the table")

    seen, gone, loose_new = [], [], False
    for k in sorted(set(before) | set(after)):
        b, a = before.get(k, 0), after.get(k, 0)
        if a > b:
            n = a - b
            seen.append((f"a {k[1]} pill" if n == 1 else f"{n} {k[1]} pills") + f" {place(k)}")
            loose_new = loose_new or k[0] == "table"
        elif a < b:
            gone.append(k)
    parts = []
    if seen:
        parts.append("I can see " + _join(seen) + " now.")
        # 7 Dec: no "I can only pick pills from the holder." after every pill on the table (it repeated
        # itself); the robot says what it can do when the person asks it to move such a pill
    if not gone_too:
        gone = []                       # 7 Dec: "... is gone" / "bin 2 is empty now" was mostly hands
    emptied = sorted({k[0] for k in gone if k[0].startswith("bin")
                      and not any(v for kk, v in after.items() if kk[0] == k[0])})
    for where in emptied:
        parts.append(f"{where[0].upper()}{where[1:]} is empty now.")
    rest = [k for k in gone if k[0] not in emptied]
    if rest:
        things = _join([f"the {k[1]} pill {place(k)}" for k in rest])
        parts.append(things[0].upper() + things[1:] + (" is" if len(rest) == 1 else " are") + " gone.")
    return " ".join(parts)


class Announcer:
    """Says scene changes out loud: after the table was calm for a moment, in one sentence,
    never while the robot is busy (talking, thinking, moving) or the user is talking.
    Changes made by the robot itself (right after a move) are not announced."""

    def __init__(self, cfg: Dict[str, Any], live: LivePerception, voice: Any,
                 can_speak: Optional[Callable[[], bool]] = None,
                 on_said: Optional[Callable[[str], None]] = None,
                 log_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
                 after_said: Optional[Callable[[str], None]] = None,
                 confirmed: Optional[Callable[[Tuple[str, str]], Optional[bool]]] = None) -> None:
        lc = live_cfg(cfg)
        # (where, colour) of a pill outside the holder -> True (the VLM checked it: a pill), False (not a
        # pill), None (not checked yet: wait). 7 Dec: a reflection in bin 1 was announced as a yellow pill.
        self.confirmed = confirmed
        self.enabled = bool(lc["announce"])
        self.delay = float(lc["announce_delay_s"])
        self.gone_too = bool(lc.get("announce_gone", False))
        self.gap = float(lc.get("announce_gap_s", 8.0))
        self.last_said_t = -1e9
        self.live, self.voice = live, voice
        self.can_speak = can_speak or (lambda: True)
        self.on_said = on_said
        self.after_said = after_said       # e.g. print the "you  >" prompt again
        self.log_event = log_event
        self.told: Optional[Dict[str, Optional[str]]] = None   # what the user was last told / saw us do
        self.told_spots: Optional[Dict[Tuple[str, str], int]] = None    # None = not searched yet
        self.last_event = 0.0
        self.pending = False
        self.said: List[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        live.add_listener(self.on_event)

    def _state(self) -> Tuple[Dict[str, Optional[str]], Dict[str, bool]]:
        sc = self.live.scene(timeout=0.0)
        return ({h.name: ((h.color or "?") if h.occupied else None) for h in sc.holes},
                {h.name: h.uncertain for h in sc.holes})

    def _spots(self) -> Tuple[Optional[Dict[Tuple[str, str], int]], Dict[Tuple[str, str], str]]:
        sc = self.live.scene(timeout=0.0)
        if not sc.spots_known:
            return None, {}
        count: Dict[Tuple[str, str], int] = {}
        places: Dict[Tuple[str, str], str] = {}
        for s in sc.spots:
            count[s.key()] = count.get(s.key(), 0) + 1
            places.setdefault(s.key(), s.place())
        return count, places

    def on_event(self, ev: SceneEvent) -> None:
        if self.log_event is not None:
            self.log_event("scene_event", {"kind": ev.kind, "hole": ev.hole, "color": ev.color,
                                           "old": ev.old, "by_robot": ev.by_robot})
        with self._lock:
            self.last_event = ev.t or time.monotonic()
            if ev.by_robot:
                self.told = None          # take the new state silently (the robot did it)
            else:
                self.pending = True

    def tick(self, now: Optional[float] = None) -> str:
        """Check once whether to say something now; returns what was said ('' = nothing)."""
        now = time.monotonic() if now is None else now
        if not self.live.ready():
            return ""
        with self._lock:
            if self.told is None:
                self.told = self._state()[0]
                self.told_spots = self._spots()[0]
                self.pending = False
                return ""
            if self.told_spots is None:              # the table search came later: take it silently
                self.told_spots = self._spots()[0]
            if not self.pending or now - self.last_event < self.delay or self.live.paused:
                return ""
            if now - self.last_said_t < self.gap:
                return ""                        # not a running commentary: one sentence, then quiet
            if not self.enabled or not self.can_speak():
                return ""
            state, unsure = self._state()
            spots, places = self._spots()
            if spots is not None and self.confirmed is not None:
                waiting = False
                for k in list(spots):
                    if spots[k] > (self.told_spots or {}).get(k, 0):
                        ok = self.confirmed(k)
                        if ok is None:
                            waiting = True                # ask again on a later tick
                        if not ok:
                            spots[k] = (self.told_spots or {}).get(k, 0)
                if waiting and now - self.last_event < 15.0:
                    return ""
            text = " ".join(t for t in (describe_change(self.told, state, unsure),
                                        describe_spot_change(self.told_spots or {}, spots or {}, places,
                                                             gone_too=self.gone_too)
                                        if spots is not None and self.told_spots is not None else "") if t)
            self.told, self.told_spots, self.pending = state, spots, False
        if text:
            self.last_said_t = now
            self.said.append(text)
            if self.log_event is not None:
                self.log_event("announce", {"said": text})
            if self.on_said is not None:
                self.on_said(text)
            self.voice.say(text)
            if self.after_said is not None:
                self.after_said(text)
        return text

    def start(self) -> "Announcer":
        def loop() -> None:
            while not self._stop.wait(0.2):
                try:
                    self.tick()
                except Exception:  # noqa: BLE001
                    log.exception("announcer failed")
        self._thread = threading.Thread(target=loop, name="announcer", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


# ============================================================ live view ===
COLOR_BGR = {**SIM_BGR, "grey": (150, 150, 150), "white": (235, 235, 235)}


def _text(img, s: str, org: Tuple[int, int], scale: float = 0.5, color=(255, 255, 255), thick: int = 1) -> None:
    import cv2
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _fit(s: str, n: int) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 3] + "..."


def draw_plan(img, m: Any, plan: Dict[str, Any]) -> None:
    """The robot's plan on the overhead picture: numbered rings around the pills it is about to take
    with an arrow to each one's bin (the pill being moved now: thick yellow), dashed cyan rings and
    "?" for a proposal, and the one-line reason at the top."""
    import cv2
    r = int(m.radius()) + 6

    def pos(s: Dict[str, Any]) -> Optional[Tuple[int, int]]:
        if s.get("xy"):
            return int(s["xy"][0]), int(s["xy"][1])
        xy = m.holes.get(s.get("hole"))
        return (int(xy[0]), int(xy[1])) if xy is not None else None

    def bin_centre(b: Any) -> Optional[Tuple[int, int]]:
        box = m.bins.get(int(b)) if str(b).isdigit() else None
        if box is None:
            return None
        x1, y1, x2, y2 = box
        return int((x1 + x2) / 2), int((y1 + y2) / 2)

    for s in plan.get("proposal") or []:
        p, bc = pos(s), bin_centre(s.get("bin"))
        if p is None:
            continue
        for a in range(0, 360, 40):                        # a dashed ring: "only proposed"
            cv2.ellipse(img, p, (r, r), 0, a, a + 22, (255, 230, 0), 2)
        if bc is not None:
            cv2.arrowedLine(img, p, bc, (255, 230, 0), 1, tipLength=0.06)
        _text(img, "?", (p[0] + r + 2, p[1] - r + 4), 0.55, (255, 230, 0))
    for s in reversed(plan.get("steps") or []):
        p, bc = pos(s), bin_centre(s.get("bin"))
        if p is None:
            continue
        active = bool(s.get("active"))
        col = (0, 230, 255) if active else (255, 255, 255)
        cv2.circle(img, p, r + (3 if active else 0), (0, 0, 0), 5)
        cv2.circle(img, p, r + (3 if active else 0), col, 3 if active else 2)
        if bc is not None:
            cv2.arrowedLine(img, p, bc, col, 2 if active else 1, tipLength=0.06)
        _text(img, str(s.get("n", "")), (p[0] - r - 14, p[1] - r + 2), 0.55, col)
    why = (plan.get("why") or "").strip()
    held = plan.get("held")
    if why or held:
        y = 58
        text = "WAITING: a hand is in my way" if held else f"why: {why}"
        width = min(img.shape[1] - 8, 12 + 8 * len(text))
        img[y - 16:y + 8, 4:4 + width] = (img[y - 16:y + 8, 4:4 + width] * 0.35).astype(img.dtype)
        _text(img, _fit(text, 78), (10, y), 0.5, (60, 60, 255) if held else (180, 255, 255))


class LiveView:
    """The live window: overhead camera + what the robot sees, does, heard and said.

    Keys in the window: w = wrist camera on/off, q = close the window (the robot keeps running),
    space = push-to-talk (hold it while you speak). The emergency stop key (Esc) works as always.
    8 Dec: the plan is drawn on the picture - a ring around every pill the robot is about to take
    (numbered, an arrow to its bin), a dashed ring for a proposal that waits for yes / no, the one-line
    reason, and a hand it sees (red = in the arm's way).
    """

    TITLE = "Intuitive Robot - live"

    def __init__(self, cfg: Dict[str, Any], frames: Any, eyes: Any, live: Optional[LivePerception] = None,
                 status: Optional[Callable[[], Dict[str, Any]]] = None,
                 chat: Optional[Callable[[], Tuple[str, str]]] = None,
                 plan: Optional[Callable[[], Dict[str, Any]]] = None,
                 talk: Optional[Callable[[str], None]] = None) -> None:
        lc = live_cfg(cfg)
        self.frames, self.eyes, self.live = frames, eyes, live
        self.status = status or (lambda: {})
        self.plan = plan or (lambda: {})
        self.talk = talk                      # talk("down" | "up" | "tap"): push-to-talk keys
        self.chat = chat or (lambda: ("", ""))
        self.fps = max(1.0, float(lc["view_fps"]))
        self.show_wrist = bool(lc["wrist"])
        self.zoom = int(lc["zoom"])
        self.backend = str(lc.get("window_backend", "auto")).lower()   # auto | opencv | tk
        self.closed = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.shown = 0
        self.error = ""

    def render(self, img, wrist=None):
        """Draw everything (no window needed: also used by the tests).

        Left: the overhead picture with hole circles and bin boxes. Right: a panel with a
        close-up of the holder (the holes are small in the full picture) and, if switched
        on, the wrist camera. Top bar: the arm. Bottom bar: last heard / last said.
        """
        import cv2
        import numpy as np
        main = img.copy()
        h, w = main.shape[:2]
        m = self.eyes.map
        r = m.radius()
        scene = self.live.scene(timeout=0.0) if self.live is not None else None
        st = self.live.status() if self.live is not None else {}
        for n, (x1, y1, x2, y2) in m.bins.items():
            cv2.rectangle(main, (x1, y1), (x2, y2), (255, 160, 0), 2)
            _text(main, f"bin {n}", (min(x1, x2), min(y1, y2) - 6), 0.5, (255, 200, 80))
        for sp in (scene.spots if scene is not None else []):
            col = COLOR_BGR.get(sp.color, (0, 200, 255))
            cv2.circle(main, (sp.x, sp.y), sp.r + 4, (0, 0, 0), 3)
            cv2.circle(main, (sp.x, sp.y), sp.r + 4, col, 2)
            _text(main, sp.color, (sp.x + sp.r + 6, sp.y + 4), 0.42, col)
        labels = []
        for name, (x, y) in m.holes.items():
            hole = scene.hole(name) if scene is not None else None
            if hole is None or not hole.occupied:
                col, lab = (90, 220, 90), "empty"
            else:
                col = COLOR_BGR.get(hole.color or "", (0, 200, 255))
                lab = (hole.color or "pill") + ("?" if hole.uncertain else "")
            cv2.circle(main, (x, y), r + 2, (0, 0, 0), 3)
            cv2.circle(main, (x, y), r + 2, col, 2)
            labels.append((name, x, y, col, lab))
        try:
            draw_plan(main, m, self.plan() or {})
        except Exception:  # noqa: BLE001
            log.exception("drawing the plan failed")
        hand = st.get("hand") if st else None
        if hand:
            col = (60, 60, 255) if hand.get("in_holder") else (255, 200, 0)
            x1, y1, x2, y2 = hand["box"]
            cv2.rectangle(main, (x1, y1), (x2, y2), col, 2)
            cv2.circle(main, tuple(hand["tip"]), 6, col, -1)
            _text(main, "hand in the way - the arm waits" if hand.get("in_holder") else "hand",
                  (x1, max(56, y1 - 6)), 0.5, col)
        pw = w // 2
        panel = np.full((h, pw, 3), 30, np.uint8)
        yb = 48
        if self.zoom and m.holes:
            cx, cy = m.centre()
            half = int(m.spacing() * 1.25)
            x0, y0 = max(0, cx - half), max(0, cy - half)
            crop = img[y0:min(h, cy + half), x0:min(w, cx + half)]
            if crop.size:
                k = min((pw - 12) / max(crop.shape[1], 1), (h // 2 + 20) / max(crop.shape[0], 1))
                z = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
                for name, x, y, col, lab in labels:
                    zx, zy, zr = int((x - x0) * k), int((y - y0) * k), max(4, int(r * k))
                    cv2.circle(z, (zx, zy), zr, (0, 0, 0), 4)
                    cv2.circle(z, (zx, zy), zr, col, 2)
                    _text(z, f"{name}: {lab}", (max(2, zx - zr - 20), max(14, zy - zr - 8)), 0.45, col)
                zh = z.shape[0]
                panel[yb:yb + zh, 6:6 + z.shape[1]] = z[:zh]
                _text(panel, "holder close-up", (10, yb + 16), 0.45)
                yb += zh + 8
        if self.show_wrist:
            if wrist is not None:
                ww = pw - 12
                wh = int(wrist.shape[0] * ww / wrist.shape[1])
                wh = min(wh, h - 50 - yb)
                if wh > 20:
                    panel[yb:yb + wh, 6:6 + ww] = cv2.resize(wrist, (ww, wh))
                    _text(panel, "wrist camera", (10, yb + 16), 0.45)
            else:
                _text(panel, "no wrist picture", (10, yb + 20), 0.45, (0, 200, 255))
        else:
            _text(panel, "w = wrist camera, q = close window", (10, h - 56), 0.4, (170, 170, 170))
        out = np.hstack([main, panel])
        W = out.shape[1]
        out[:40] = (out[:40].astype(np.float32) * 0.35).astype(np.uint8)
        a = self.status() or {}
        state = str(a.get("state", "") or "idle")
        arm = f"ARM: {state}"
        if a.get("of"):
            arm += f"  step {a.get('step')}/{a.get('of')}"
        if a.get("phase"):
            arm += f"  {a.get('phase')}"
        if a.get("target"):
            arm += f"  target: {a.get('target')}"
        _text(out, _fit(arm, 110), (8, 16), 0.5, (0, 255, 255) if state not in ("idle", "") else (255, 255, 255))
        if st:
            eyes = f"EYES: {st.get('fps', 0):.0f} Hz" + (f"  paused ({st['paused']})" if st.get("paused")
                                                         else "  watching")
            if not st.get("ready"):
                eyes += "  (waiting for a calm picture)"
            eyes += f"   cover {st.get('cover', 0):.0f}"      # > live.cover_diff = paused
        else:
            eyes = "EYES: picture only"
        _text(out, _fit(eyes, 110), (8, 34), 0.45, (0, 165, 255) if st.get("paused") else (180, 255, 180))
        heard, said = self.chat()
        out[h - 44:] = (out[h - 44:].astype(np.float32) * 0.35).astype(np.uint8)
        _text(out, _fit(f"heard: {heard or '-'}", 120), (8, h - 26), 0.45, (255, 230, 180))
        _text(out, _fit(f"said:  {said or '-'}", 120), (8, h - 8), 0.45, (180, 230, 255))
        assert out.shape[1] == W
        return out

    def start(self) -> "LiveView":
        self._thread = threading.Thread(target=self._loop, name="live-view", daemon=True)
        self._thread.start()
        return self

    def _picture(self):
        import numpy as np
        img = self.frames.get("overhead")
        if img is None:
            img = np.zeros((480, 640, 3), np.uint8)
            _text(img, "waiting for the camera picture ...", (150, 240), 0.7, (0, 200, 255), 2)
        wrist = self.frames.get("wrist") if self.show_wrist else None
        self.shown += 1
        return self.render(img, wrist)

    def _loop(self) -> None:
        """OpenCV window if this OpenCV has one; else a Tk window (env robot_v2: LeRobot needs
        opencv-python-HEADLESS, which has no windows)."""
        try:
            backend = self.backend
            if backend in ("auto", "opencv"):
                try:
                    self._run_opencv()
                    return
                except Exception as exc:  # noqa: BLE001
                    if backend == "opencv":
                        raise
                    log.info("OpenCV window not available (%s): using a Tk window.", str(exc).splitlines()[0])
            self._run_tk()
        except Exception as exc:  # noqa: BLE001 - no screen, ...
            self.error = str(exc)
            log.warning("Live window not available: %s", exc)
        finally:
            self.closed.set()

    def _run_opencv(self) -> None:
        import cv2
        cv2.namedWindow(self.TITLE, cv2.WINDOW_NORMAL)       # raises in a headless OpenCV
        try:
            period = 1.0 / self.fps
            while not self._stop.is_set():
                t0 = time.monotonic()
                cv2.imshow(self.TITLE, self._picture())
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" ") and self.talk is not None:
                    self.talk("tap")              # OpenCV sees no key release: a tap = one sentence
                elif key == ord("w"):
                    self.show_wrist = not self.show_wrist
                elif key == ord("q"):
                    break
                try:
                    if cv2.getWindowProperty(self.TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        break                     # closed with the window's X
                except cv2.error:
                    break
                self._stop.wait(max(0.0, period - (time.monotonic() - t0)))
        finally:
            try:
                cv2.destroyWindow(self.TITLE)
            except Exception:  # noqa: BLE001
                pass

    def _run_tk(self) -> None:
        import gc
        self._tk_session()
        # Free every Tk object HERE: if Python frees them later in another thread,
        # Tcl prints "async handler deleted by the wrong thread".
        gc.collect()

    def _tk_session(self) -> None:
        import tkinter as tk
        root = tk.Tk()                       # created AND used only in this thread
        root.title(self.TITLE)
        label = tk.Label(root, bg="black")
        label.pack(fill="both", expand=True)
        period_ms = max(10, int(1000 / self.fps))
        done = {"v": False}

        def close(_event=None) -> None:
            if not done["v"]:
                done["v"] = True
                root.quit()

        def toggle(_event=None) -> None:
            self.show_wrist = not self.show_wrist

        def tick() -> None:
            if self._stop.is_set():
                close()
                return
            t0 = time.monotonic()
            out = self._picture()
            h, w = out.shape[:2]
            ppm = b"P6 %d %d 255 " % (w, h) + out[:, :, ::-1].tobytes()     # BGR -> RGB
            photo = tk.PhotoImage(width=w, height=h, data=ppm, format="PPM")
            label.configure(image=photo)
            label.image = photo              # keep a reference, or Tk shows nothing
            spent = int((time.monotonic() - t0) * 1000)
            root.after(max(1, period_ms - spent), tick)

        root.bind("<Key-w>", toggle)
        root.bind("<Key-q>", close)
        if self.talk is not None:
            root.bind("<KeyPress-space>", lambda _e: self.talk("down"))
            root.bind("<KeyRelease-space>", lambda _e: self.talk("up"))
        root.protocol("WM_DELETE_WINDOW", close)
        root.after(0, tick)
        try:
            root.mainloop()
        finally:
            label.image = None
            root.destroy()
            tick = toggle = close = None      # break the reference cycles to root  # noqa: F841

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
