"""The robot's eyes: overhead camera -> which pill is in which hole.

Two "viewers", each with its own job (measured in Phase 3, docs/PHASE3_REPORT.md):
  1. OpenCV decides EMPTY or PILL: it compares the hole with a stored picture of
     the empty holder (a pill: difference ~90, empty: ~0 to 2) and measures the
     colour. Fast (a few ms) and always the same. Runs on every live frame.
  2. The VLM (vision-language model in Ollama) only NAMES THE COLOUR of a pill
     that OpenCV found, when OpenCV is unsure (white or grey pill on the white
     holder) or when the user asks "what do you see?". It never decides whether
     a hole is empty: on our tiny hole crops it reported pills in an EMPTY holder.
"""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from robot.config import resolve
from robot.brain.language import canon_color

log = logging.getLogger(__name__)

# The VLM gets ONE picture: left half = the hole when it was empty (reference),
# right half = the same hole now. It is told that a pill IS there (OpenCV found it)
# and only names its colour. (Phase 3 test: colours 4 of 4 right with this picture.)
VLM_SYSTEM = ("You look at one picture made of two close-up photos taken from above of the SAME round "
              "hole in a white plastic pill holder. LEFT half: the hole when it was empty. RIGHT half: "
              "the same hole now, with a pill standing in it (a small cylinder, it may lean to one side). "
              "Name the colour of the pill in the RIGHT half. Reply with ONE JSON object and nothing else: "
              '{"color": "<one simple colour word>"}')
VLM_USER = "What colour is the pill in the right half?"


# ------------------------------------------------------------------ data ---
@dataclass
class Hole:
    name: str
    occupied: bool = False
    color: Optional[str] = None
    uncertain: bool = False
    cv_color: Optional[str] = None
    vlm_color: Optional[str] = None
    diff: float = 0.0               # how different from the empty reference (0-255)


@dataclass
class Spot:
    """A pill seen OUTSIDE the holes: in a bin or anywhere else on the table.
    The arm can only pick from the holes, so these are only seen, never picked."""
    where: str                 # "bin 1", "bin 2", ... or "table"
    color: str
    x: int
    y: int
    r: int = 6                 # radius in pixels (for drawing)
    near: str = ""             # table only: "the holder", "bin 1", "" = in the open
    area: int = 0
    # 7 Dec: finer place and pose. detail: "" | "holder top" (lying ON the holder, not in a hole)
    # | "bin edge" (on the rim / just outside a bin) | "floor" (outside the white board).
    detail: str = ""
    elong: float = 1.0         # long / short axis of the blob: a capsule on its side is long
    angle: float = 0.0         # direction of the long axis in the picture, degrees (0 = along x)
    checked: str = ""          # what the VLM said it is ("" = not asked yet)

    @property
    def pose(self) -> str:
        """'lying' | 'standing' | 'unsure' (from the blob shape; seen from above at an angle a
        standing pill also looks a bit long, so only clear cases count)."""
        if self.elong >= 1.7:
            return "lying"
        if self.elong <= 1.25:
            return "standing"
        return "unsure"

    def place(self) -> str:
        """'in bin 1' | 'on the edge of bin 1' | 'on top of the holder' | 'on the floor' |
        'on the table near the holder' | 'on the table'"""
        if self.detail == "bin edge":
            return f"on the edge of {self.near or self.where}"
        if self.where.startswith("bin"):
            return f"in {self.where}"
        if self.detail == "holder top":
            return "on top of the holder"
        if self.detail == "floor":
            return "on the floor" + (f" near {self.near}" if self.near else "")
        return "on the table" + (f" near {self.near}" if self.near else "")

    def key(self) -> Tuple[str, str]:
        """(where, colour): what is counted. The landmark ("near the holder") is left out, so a
        pill between two landmarks does not flicker between two keys."""
        return self.where, self.color


def spots_words(spots: List["Spot"]) -> List[str]:
    """['a blue pill in bin 1', '2 red pills on the table near the holder']"""
    count: Dict[Tuple[str, str], int] = {}
    for s in spots:
        k = (s.place(), s.color)
        count[k] = count.get(k, 0) + 1
    return [(f"a {c} pill" if n == 1 else f"{n} {c} pills") + f" {place}"
            for (place, c), n in sorted(count.items(), key=lambda kv: (not kv[0][0].startswith("in bin"), kv[0]))]


@dataclass
class Scene:
    holes: List[Hole] = field(default_factory=list)
    bins: Dict[int, Dict[str, int]] = field(default_factory=dict)   # coloured pixels per bin
    used_vlm: bool = False
    spots: List[Spot] = field(default_factory=list)                 # pills outside the holes
    spots_known: bool = False        # the whole table was searched (False = only the holes)

    def occupied(self) -> List[Hole]:
        return [h for h in self.holes if h.occupied]

    def hole(self, name: str) -> Optional[Hole]:
        return next((h for h in self.holes if h.name == name), None)

    def in_bin(self, number: int, color: Optional[str] = None) -> List[Spot]:
        return [s for s in self.spots if s.where == f"bin {int(number)}" and (color is None or s.color == color)]

    def loose(self, color: Optional[str] = None) -> List[Spot]:
        """Pills on the table (not in the holder, not in a bin)."""
        return [s for s in self.spots if s.where == "table" and (color is None or s.color == color)]

    def outside(self, color: Optional[str] = None) -> List[Spot]:
        return [s for s in self.spots if color is None or s.color == color]

    def describe(self) -> str:
        occ = self.occupied()
        if not occ:
            text = "The pill holder is empty."
        else:
            parts = [f"a {h.color or 'pill of unknown colour'} pill in the {h.name} hole" for h in occ]
            text = "I see " + _join(parts) + "."
            empty = [h.name for h in self.holes if not h.occupied]
            if empty:
                text += f" The {_join(empty)} hole{' is' if len(empty) == 1 else 's are'} empty."
        if self.spots:
            text += " Outside the holder I see " + _join(spots_words(self.spots)) + "."
        return text

    def summary(self) -> Dict[str, Any]:
        return {h.name: (h.color if h.occupied else "empty") + ("?" if h.uncertain else "")
                for h in self.holes}


def _elongation(mask) -> Tuple[float, float]:
    """(long / short axis, angle of the long axis in degrees) of one blob, from its second moments."""
    import math

    import numpy as np
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return 1.0, 0.0
    x = xs - xs.mean()
    y = ys - ys.mean()
    a, b, c = float((x * x).mean()), float((x * y).mean()), float((y * y).mean())
    common = math.sqrt(max(0.0, ((a - c) / 2) ** 2 + b * b))
    l1, l2 = (a + c) / 2 + common, (a + c) / 2 - common
    ratio = math.sqrt(l1 / l2) if l2 > 1e-6 else 9.0
    return round(min(ratio, 9.0), 2), round(math.degrees(0.5 * math.atan2(2 * b, a - c)), 1)


def _join(parts: List[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


# --------------------------------------------------------- colour (OpenCV) --
# 10 Dec robot test: shadows of a cable and of the rail (olive-brown, brightness ~95) were read as
# "yellow pills". Yellow and orange plastic pills are bright (~200); a dark warm colour is brown.
WARM_MIN_VAL = 130


def classify_pixels(bgr) -> Dict[str, int]:
    """Count the pixels of each colour class in a BGR pixel array of shape (N, 3)."""
    import cv2
    import numpy as np
    if bgr.size == 0:
        return {}
    hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    black = v < 55
    pale = (~black) & (s < 55)
    col = (~black) & (~pale)
    counts = {
        "black": int(black.sum()),
        "white": int((pale & (v >= 150)).sum()),
        "grey": int((pale & (v < 150)).sum()),
        "red": int((col & ((h < 9) | (h >= 170))).sum()),
        "orange": int((col & (h >= 9) & (h < 21) & (v >= WARM_MIN_VAL)).sum()),
        "yellow": int((col & (h >= 21) & (h < 35) & (v >= WARM_MIN_VAL)).sum()),
        "brown": int((col & (h >= 9) & (h < 35) & (v < WARM_MIN_VAL)).sum()),   # shadows, cables, wood
        "green": int((col & (h >= 35) & (h < 88)).sum()),
        "blue": int((col & (h >= 88) & (h < 131)).sum()),
        "purple": int((col & (h >= 131) & (h < 150)).sum()),
        "pink": int((col & (h >= 150) & (h < 170)).sum()),
    }
    return counts


def dominant(counts: Dict[str, int]) -> Tuple[Optional[str], float]:
    total = sum(counts.values())
    if not total:
        return None, 0.0
    name = max(counts, key=counts.get)
    return name, counts[name] / total


# ------------------------------------------------------------ calibration --
class SceneMap:
    """Where the holes and bins are in the overhead image (saved by setup-scene)."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.path = resolve(str(cfg["perception"].get("scene_file", "data/scene.json")))
        self.holes: Dict[str, List[int]] = {}       # name -> [x, y]
        self.bins: Dict[int, List[int]] = {}        # number -> [x1, y1, x2, y2]
        self.empty: Dict[str, List[float]] = {}     # name -> mean BGR of the empty hole
        self.empty_image = self.path.with_name("scene_empty.png")

    @classmethod
    def from_points(cls, cfg: Dict[str, Any], holes: Dict[str, List[int]],
                    bins: Dict[int, List[int]]) -> "SceneMap":
        """A map that lives only in memory (the simulated table)."""
        m = cls(cfg)
        m.holes = {k: [int(v[0]), int(v[1])] for k, v in holes.items()}
        m.bins = {int(k): [int(c) for c in v] for k, v in bins.items()}
        return m

    def centre(self) -> Tuple[int, int]:
        """Middle of the holder (between the holes): used to notice a hand or the arm over it."""
        pts = list(self.holes.values())
        return (int(sum(p[0] for p in pts) / len(pts)), int(sum(p[1] for p in pts) / len(pts)))

    def load(self) -> bool:
        if not self.path.exists():
            return False
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.holes = {k: list(v) for k, v in data.get("holes", {}).items()}
        self.bins = {int(k): list(v) for k, v in data.get("bins", {}).items()}
        self.empty = data.get("empty", {})
        return bool(self.holes)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(
            {"holes": self.holes, "bins": {str(k): v for k, v in self.bins.items()},
             "empty": self.empty}, indent=2), encoding="utf-8")

    def spacing(self) -> float:
        """Distance between the two closest holes, in pixels."""
        pts = list(self.holes.values())
        dists = [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
                 for i, a in enumerate(pts) for b in pts[i + 1:]]
        return min(dists) if dists else 80.0

    def radius(self) -> int:
        return max(4, int(self.spacing() * float(self.cfg["perception"].get("hole_radius_factor", 0.16))))


# ---------------------------------------------------------------- camera ---
def grab_frame(cfg: Dict[str, Any], source: Any = None):
    """One fresh picture from the overhead camera (or from an image file)."""
    import cv2
    cam = cfg["cameras"]
    src = cam.get("overhead_index", 0) if source is None else source
    if isinstance(src, str) and not src.isdigit():
        img = cv2.imread(str(resolve(src)))
        if img is None:
            raise RuntimeError(f"Could not read image file: {src}")
        return img
    index = int(src)
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {index}. Is another program using it? "
                "Is cameras.overhead_index in config.yaml right? (lerobot-find-cameras)")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get("width", 640)))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get("height", 480)))
        frame = None
        for _ in range(12):                 # let exposure settle, drop old frames
            ok, f = cap.read()
            if ok:
                frame = f
        if frame is None:
            raise RuntimeError(f"Camera {index} opened but gave no picture.")
        return frame
    finally:
        cap.release()


# ------------------------------------------------------------------ eyes ---
PALE = ("white", "grey")


class Eyes:
    def __init__(self, cfg: Dict[str, Any], vlm: Any = None, frame_source: Any = None,
                 scene_map: Optional[SceneMap] = None, reference: Any = None) -> None:
        """frame_source: optional function returning the newest BGR overhead picture.

        Used by the v2 runtime: the robot owns the cameras (only one program may
        open a camera on Windows), so the eyes take its pictures instead of
        opening camera 0 themselves.
        scene_map / reference: an in-memory map and empty-holder picture (simulated table).
        """
        self.cfg, self.vlm = cfg, vlm
        self.frame_source = frame_source
        if scene_map is None:
            self.map = SceneMap(cfg)
            self.ready = self.map.load()
        else:
            self.map, self.ready = scene_map, bool(scene_map.holes)
        self.out_dir = self.map.path.parent
        self._ref = reference
        self._ref_loaded = reference is not None
        self._masks: Dict[Tuple[str, Tuple[int, int]], Any] = {}
        # 10 Dec: the camera had moved ~10 px since setup-scene: every hole sampled the white plate
        # beside it ("three white pills" in an empty holder), the bin boxes reached onto the cream
        # table ("a yellow pill in bin 2"). align() finds the shift and moves the map with it.
        self.base_holes = {k: list(v) for k, v in self.map.holes.items()}   # as setup-scene saved them
        self.base_bins = {k: list(v) for k, v in self.map.bins.items()}
        self._ref_raw = None                 # the saved empty-table picture, unwarped
        self._ref_holes: Optional[Dict[str, List[int]]] = None   # the holes in the (warped) reference
        self._align_m = None                 # the last camera transform (reference -> now), 2x3
        self.align_info: Dict[str, Any] = {}
        self.map_version = 0                 # +1 whenever the map moves (the app redraws, caches reset)
        self.live = None            # robot.senses.live.LivePerception, when the live view runs
        # The VLM shares GPU 1 with the VLA. Measured 26 Nov (gpu-report): one VLA inference takes
        # 485 ms alone but 1023 ms while the VLM works. So the VLM is not asked while the arm moves
        # (vlm.pause_while_arm_moves): the colour then stays "unsure" until the arm is back.
        self.vlm_paused: Optional[Callable[[], bool]] = None
        self.vlm_skipped = 0

    # -- helpers --
    def _mask(self, shape, key: str, x: int, y: int, r: int):
        """Pixel indices of a disc (cached per picture size: the live loop measures 10x per second)."""
        import numpy as np
        k = (key, (int(shape[0]), int(shape[1])))
        if k not in self._masks:
            h, w = shape[:2]
            yy, xx = np.ogrid[:h, :w]
            self._masks[k] = np.nonzero((xx - x) ** 2 + (yy - y) ** 2 <= r * r)
        return self._masks[k]

    def _disc(self, img, name: str):
        x, y = self.map.holes[name]
        return img[self._mask(img.shape, name, x, y, self.map.radius())]

    def _disc_ref(self, ref, name: str):
        """The same hole in the empty-table picture (where it lies THERE - the holder may have been
        bumped on its own, see align())."""
        x, y = (self._ref_holes or self.map.holes)[name]
        return ref[self._mask(ref.shape, "ref:" + name, x, y, self.map.radius())]

    def reference(self):
        """The picture of the EMPTY holder (loaded once), aligned to the camera's view now."""
        if not self._ref_loaded:
            import cv2
            self._ref = cv2.imread(str(self.map.empty_image)) if self.map.empty_image.exists() else None
            self._ref_loaded = True
        return self._ref

    # -- the camera or the holder moved since setup-scene --
    def align(self, img, max_shift: float = 40.0, max_deg: float = 4.0, min_cc: float = 0.6) -> Dict[str, Any]:
        """Find how the camera's view moved since setup-scene (ECC, a shift + a small turn, ~50 ms),
        then move the holes, the bins and the empty-table picture with it. Then a local search moves
        the holes again if the holder alone was bumped. Refuses big or doubtful shifts (then
        setup-scene is needed). Returns {"ok", "changed", "dx", "dy", "deg", "cc", "holder", "why"}."""
        import cv2
        import numpy as np
        if self._ref_raw is None:
            self._ref_raw = self.reference()
        raw = self._ref_raw
        if raw is None or img is None or raw.shape != img.shape or not self.base_holes:
            return {"ok": False, "why": "no reference picture"}
        h, w = img.shape[:2]
        f = 2
        g0 = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), (w // f, h // f)).astype(np.float32)
        g1 = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (w // f, h // f)).astype(np.float32)
        m = np.eye(2, 3, dtype=np.float32)
        if self._align_m is not None:
            m = self._align_m.astype(np.float32).copy()
            m[:, 2] /= f
        try:
            cc, m = cv2.findTransformECC(g0, g1, m, cv2.MOTION_EUCLIDEAN,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
        except cv2.error:
            return {"ok": False, "why": "the pictures do not match"}
        m[:, 2] *= f
        deg = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
        pts = np.array([[x, y, 1.0] for x, y in self.base_holes.values()])
        moved = pts @ m.T
        centre_shift = float(np.abs(moved - pts[:, :2]).max())
        info: Dict[str, Any] = {"cc": round(float(cc), 3), "dx": round(float(m[0, 2]), 1),
                                "dy": round(float(m[1, 2]), 1), "deg": round(deg, 2),
                                "shift_px": round(centre_shift, 1)}
        if cc < min_cc or abs(deg) > max_deg or centre_shift > max_shift:
            info.update(ok=False, why=f"the view moved too much or is unclear (shift {centre_shift:.0f} px, "
                                      f"turn {deg:.1f} deg, match {cc:.2f}) - run setup-scene")
            self.align_info = info
            return info
        holes_g = {k: [int(round(p[0])), int(round(p[1]))] for k, p in zip(self.base_holes, moved)}
        bins = {}
        for n, (x1, y1, x2, y2) in self.base_bins.items():
            c = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x1, y2, 1.0], [x2, y2, 1.0]]) @ m.T
            bins[n] = [int(round(c[:, 0].min())), int(round(c[:, 1].min())),
                       int(round(c[:, 0].max())), int(round(c[:, 1].max()))]
        warped = cv2.warpAffine(raw, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        # the holder alone may have been bumped: look for it near where the camera shift puts it
        holes = dict(holes_g)
        xs = [p[0] for p in holes_g.values()]
        ys = [p[1] for p in holes_g.values()]
        d = int(0.9 * self.map.spacing())
        x1, y1, x2, y2 = max(0, min(xs) - d), max(0, min(ys) - d), min(w, max(xs) + d), min(h, max(ys) + d)
        s = 14
        info["holder"] = [0, 0]
        if x2 - x1 > 10 and y2 - y1 > 10 and x1 - s >= 0 and y1 - s >= 0 and x2 + s <= w and y2 + s <= h:
            tpl = cv2.cvtColor(warped[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            area = cv2.cvtColor(img[y1 - s:y2 + s, x1 - s:x2 + s], cv2.COLOR_BGR2GRAY)
            res = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
            _, best, _, loc = cv2.minMaxLoc(res)
            ox, oy = loc[0] - s, loc[1] - s
            info["holder_match"] = round(float(best), 3)
            if best >= 0.6 and max(abs(ox), abs(oy)) >= 2:
                holes = {k: [p[0] + ox, p[1] + oy] for k, p in holes_g.items()}
                info["holder"] = [int(ox), int(oy)]
        old = {k: list(v) for k, v in self.map.holes.items()}
        change = max(max(abs(holes[k][0] - old[k][0]), abs(holes[k][1] - old[k][1])) for k in holes)
        change = max(change, max((max(abs(a - b) for a, b in zip(bins[n], self.map.bins.get(n, bins[n])))
                                  for n in bins), default=0))
        info["ok"] = True
        info["changed"] = change >= 2 or self._align_m is None and centre_shift >= 2
        if info["changed"]:
            self.map.holes = holes
            self.map.bins = bins
            self._ref = warped
            self._ref_holes = holes_g
            self._masks.clear()
            self.map_version += 1
        self._align_m = m
        self.align_info = info
        return info

    def _crop(self, img, name: str, size: int = 224):
        import cv2
        x, y = self.map.holes[name]
        half = max(8, int(self.map.spacing() * 0.8))   # the hole + some holder around it
        h, w = img.shape[:2]
        crop = img[max(0, y - half):min(h, y + half), max(0, x - half):min(w, x + half)]
        return cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)

    def _vlm_png(self, img, name: str) -> bytes:
        """Left: the empty hole (reference). Right: the hole now."""
        import cv2
        import numpy as np
        now = self._crop(img, name)
        ref = self.reference()
        left = self._crop(ref, name) if ref is not None and ref.shape == img.shape else np.full_like(now, 255)
        both = np.hstack([left, np.zeros((now.shape[0], 8, 3), np.uint8), now])
        return cv2.imencode(".png", both)[1].tobytes()

    def vlm_ok(self) -> bool:
        if not (self.vlm is not None and getattr(self.vlm, "enabled", False)):
            return False
        if self.vlm_paused is not None and (self.cfg.get("vlm") or {}).get("pause_while_arm_moves", True):
            try:
                if self.vlm_paused():
                    self.vlm_skipped += 1
                    return False
            except Exception:  # noqa: BLE001
                pass
        return True

    def vlm_color(self, img, name: str) -> Optional[str]:
        """Ask the VLM for the colour of the pill in this hole (None = no usable answer)."""
        if not self.vlm_ok():
            return None
        answer = self.vlm.chat_json(VLM_SYSTEM, VLM_USER, [self._vlm_png(img, name)])
        if not isinstance(answer, dict):
            return None
        return canon_color(answer.get("color"))

    def learn_empty(self, img) -> None:
        """Remember how every hole looks when it is empty."""
        import cv2
        for name in self.map.holes:
            px = self._disc(img, name)
            self.map.empty[name] = [float(c) for c in px.mean(axis=0)]
        cv2.imwrite(str(self.map.empty_image), img)
        self.map.save()
        self._ref, self._ref_loaded = img.copy(), True
        self.ready = True

    # -- measuring (OpenCV only, fast) --
    def measure(self, img) -> Tuple[List[Hole], Dict[int, Dict[str, int]], float]:
        """OpenCV on one picture: holes (empty / colour), coloured pixels per bin, and how
        different the MIDDLE of the holder is from the empty picture (large = something covers it)."""
        import numpy as np
        thr = float(self.cfg["perception"].get("occupied_diff", 22))
        ref = self.reference()
        if ref is not None and ref.shape != img.shape:
            ref = None
        holes: List[Hole] = []
        for name in self.map.holes:
            px = self._disc(img, name)
            if ref is not None:
                diff = float(np.abs(px.astype(np.int16) - self._disc_ref(ref, name).astype(np.int16)).mean())
            elif name in self.map.empty:
                diff = float(np.abs(px.mean(axis=0) - np.array(self.map.empty[name])).mean())
            else:
                diff = -1.0
            cv_color, share = dominant(classify_pixels(px))
            if diff >= 0:
                occ = diff > thr
            else:                               # no reference: coloured or black = pill
                occ = cv_color not in PALE and share > 0.35
            hole = Hole(name=name, occupied=occ, cv_color=cv_color if occ else None, diff=diff)
            hole.color = hole.cv_color
            hole.uncertain = bool(occ and cv_color in PALE)   # pale pill on a white holder
            holes.append(hole)
        bins: Dict[int, Dict[str, int]] = {}
        for number, (x1, y1, x2, y2) in self.map.bins.items():
            box = img[min(y1, y2):max(y1, y2), min(x1, x2):max(x1, x2)].reshape(-1, 3)
            bins[number] = {k: v for k, v in classify_pixels(box).items() if k not in ("black", "white", "grey")}
        cover = 0.0
        if ref is not None and self.map.holes:
            # 7 Dec: % of the holder area that looks different from the empty table. A hand or the
            # arm covers a large part of it; a pill lying ON the holder only ~2 %. (The old check -
            # the holder's middle only - took a pill lying across the middle for a hand and paused
            # the live eyes for good: holes and bins stayed "empty" on the 7 Dec robot test.)
            xs = [p[0] for p in self.map.holes.values()]
            ys = [p[1] for p in self.map.holes.values()]
            d = int(0.9 * self.map.spacing())
            h, w = img.shape[:2]
            x1, x2 = max(0, min(xs) - d), min(w, max(xs) + d)
            y1, y2 = max(0, min(ys) - d), min(h, max(ys) + d)
            if x2 > x1 and y2 > y1:
                diff = np.abs(img[y1:y2, x1:x2].astype(np.int16) - ref[y1:y2, x1:x2].astype(np.int16)).max(axis=2)
                cover = float((diff > 45).mean() * 100.0)
        return holes, bins, cover

    # -- the whole table: pills in the bins and anywhere else (OpenCV only, ~5 ms) --
    def _spot_masks(self, shape) -> Dict[str, Any]:
        """Fixed masks per picture size: where NOT to search (holes, ignore boxes) and the bins."""
        import cv2
        import numpy as np
        key = ("_spots", (int(shape[0]), int(shape[1])))
        if key in self._masks:
            return self._masks[key]
        h, w = shape[:2]
        pc = self.cfg.get("perception") or {}
        r = self.map.radius()
        skip = np.zeros((h, w), np.uint8)
        # the holes have their own, better check. A standing pill looks shifted from its hole
        # centre (seen from above at an angle), so the whole holder plate is left out.
        for (x, y) in self.map.holes.values():
            cv2.circle(skip, (int(x), int(y)), int(max(r * 1.8, 0.45 * self.map.spacing())), 255, -1)
        for box in pc.get("ignore") or []:              # e.g. the arm in its rest pose
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(skip, (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2)), 255, -1)
        bins: Dict[int, Tuple[int, int, int, int]] = {}
        in_bin = np.zeros((h, w), np.uint8)
        grow = float(pc.get("bin_margin", 0.25))
        for number, (x1, y1, x2, y2) in self.map.bins.items():
            lx, hx, ly, hy = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
            mx, my = int((hx - lx) * grow), int((hy - ly) * grow)
            bins[int(number)] = (lx - mx, ly - my, hx + mx, hy + my)
            cv2.rectangle(in_bin, (lx - mx, ly - my), (hx + mx, hy + my), 255, -1)
        area = self._search_area((h, w), bins)
        ys, xs = np.nonzero(area)
        crop = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) if len(ys) else (0, h, 0, w)
        y0, y1, x0, x1 = crop
        self._masks[key] = {"skip": ((skip == 0) & area)[y0:y1, x0:x1], "in_bin": (in_bin > 0)[y0:y1, x0:x1],
                            "bins": bins, "area": area, "crop": crop}
        return self._masks[key]

    def _search_area(self, hw: Tuple[int, int], bins: Dict[int, Tuple[int, int, int, int]]):
        """Where pills are searched (perception.search_area):
          auto : the white board seen in the empty-table picture + the bins + the holder (default).
                 The desk around it, the floor at the picture's edge and the clutter behind the
                 arm change all day (people, light): searching there only finds false pills.
          all  : the whole camera picture.
          [[x, y], ...] : your own outline (pixels of the overhead picture)."""
        import cv2
        import numpy as np
        h, w = hw
        how = (self.cfg.get("perception") or {}).get("search_area", "auto")
        if isinstance(how, (list, tuple)) and len(how) >= 3:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.array([[int(p[0]), int(p[1])] for p in how], np.int32)], 255)
            return m > 0
        ref = self.reference()
        if str(how).lower() == "all" or ref is None or ref.shape[:2] != (h, w):
            return np.ones((h, w), bool)
        hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
        board = ((hsv[..., 1] < 28) & (hsv[..., 2] > 150)).astype(np.uint8)
        board = cv2.morphologyEx(board, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(board)
        pts = []
        if n > 1:
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if stats[big, cv2.CC_STAT_AREA] > 0.05 * h * w:          # a real board, not a reflection
                pts.append(cv2.findNonZero((lab == big).astype(np.uint8)).reshape(-1, 2))
        for (x1, y1, x2, y2) in bins.values():
            pts.append(np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]]))
        d = int(self.map.spacing())
        for (x, y) in self.map.holes.values():
            pts.append(np.array([[x - d, y - d], [x + d, y - d], [x - d, y + d], [x + d, y + d]]))
        if not pts:
            return np.ones((h, w), bool)
        hull = cv2.convexHull(np.vstack(pts).astype(np.int32))
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [hull], 255)
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))
        return m > 0

    def search_outline(self, shape=(480, 640)) -> List[List[int]]:
        """The search area as a polygon (for drawing it in the app)."""
        import cv2
        import numpy as np
        area = self._spot_masks(shape)["area"].astype(np.uint8)
        cs, _ = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs or int(area.sum()) >= area.size:
            return []
        c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 3, True)
        return [[int(p[0][0]), int(p[0][1])] for p in c]

    def find_spots(self, img) -> List[Spot]:
        """Pills OUTSIDE the holes: in the bins and on the rest of the table.

        A pill = a small, compact blob that (a) differs from the picture of the empty table
        (perception.spot_diff) and (b) has a clear colour. Black pills only count on the light
        table (in a black bin they are invisible), white pills only in the dark bins (on the
        white table they are invisible). Size limits come from the hole size, so the arm, a
        hand or a cable (large or thin) are not taken for a pill."""
        import cv2
        import numpy as np
        pc = self.cfg.get("perception") or {}
        if not pc.get("whole_table", True) or not self.map.holes or img is None:
            return []
        masks = self._spot_masks(img.shape)
        y0, y1, x0, x1 = masks["crop"]                   # only the search area's box (~2x faster)
        ref = self.reference()
        if ref is not None and ref.shape == img.shape:
            ref = ref[y0:y1, x0:x1]
        else:
            ref = None
        img = img[y0:y1, x0:x1]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        allowed = masks["skip"]
        if ref is not None:
            allowed = allowed & (cv2.absdiff(img, ref).max(axis=2) > float(pc.get("spot_diff", 35)))
        in_bin = masks["in_bin"]
        # 17 Dec: in the black bins a pill is often only partly visible (the bin's wall, other pills)
        # and in shadow: there a smaller, darker coloured patch counts too. Every candidate outside the
        # holes is checked by the VLM before the person hears of it (robot/senses/scene_vlm.py).
        colourful = ((sat >= int(pc.get("spot_sat", 90))) & (val >= 50)) | \
                    (in_bin & (sat >= int(pc.get("bin_spot_sat", 70))) & (val >= int(pc.get("bin_spot_val", 35))))
        warm_val = int(pc.get("warm_min_val", WARM_MIN_VAL))
        classes = {
            "red": colourful & ((hue < 9) | (hue >= 170)),
            "orange": colourful & (hue >= 9) & (hue < 21) & (val >= warm_val),
            "yellow": colourful & (hue >= 21) & (hue < 35) & (val >= warm_val),
            "green": colourful & (hue >= 35) & (hue < 88),
            "blue": colourful & (hue >= 88) & (hue < 131),
            "purple": colourful & (hue >= 131) & (hue < 150),
            "pink": colourful & (hue >= 150) & (hue < 170),
            "black": (val < 50) & ~in_bin,
            "white": (sat < 45) & (val >= 170) & in_bin,
        }
        r = self.map.radius()
        a_min = max(20, int(float(pc.get("spot_min_area", 0.8)) * r * r))
        a_min_bin = max(12, int(float(pc.get("bin_spot_min_area", 0.7)) * r * r))   # a partly hidden pill
        a_max = int(float(pc.get("spot_max_area", 18.0)) * r * r)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        found: List[Spot] = []
        for color, m in classes.items():
            m = (m & allowed).astype(np.uint8)
            strict = color in ("black", "white")         # no colour to go by: shape must be pill-like
            if int(m.sum()) < (a_min if strict else min(a_min, a_min_bin)):
                continue
            m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
            n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, n):
                x, y, w, h, area = (int(v) for v in stats[i])
                cx, cy = int(cents[i][0]) + x0, int(cents[i][1]) + y0
                partial = not strict and bool(in_bin[min(int(cents[i][1]), in_bin.shape[0] - 1),
                                                     min(int(cents[i][0]), in_bin.shape[1] - 1)])
                if not (a_min_bin if partial else a_min) <= area <= a_max:
                    continue
                aspect = max(w, h) / max(1, min(w, h))
                fill = area / float(max(1, w * h))
                if aspect > (3.0 if strict else 5.0 if partial else 4.0) or \
                        fill < (0.45 if strict else 0.25 if partial else 0.3):
                    continue
                el, ang = _elongation(lab == i)
                found.append(Spot(where=self._where(cx, cy, masks["bins"]), color=color, x=cx, y=cy,
                                  r=max(4, int(max(w, h) / 2)), area=area, elong=el, angle=ang))
        # one pill can show two colour classes (red + pink in a highlight): keep the bigger part
        found.sort(key=lambda s: -s.area)
        spots: List[Spot] = []
        for s in found:
            if all((s.x - o.x) ** 2 + (s.y - o.y) ** 2 > (1.3 * max(s.r, o.r, r)) ** 2 for o in spots):
                spots.append(s)
        for s in spots:
            if s.where == "table":
                s.near = self._near(s.x, s.y, masks["bins"])
            s.detail = self._detail(s, masks["bins"])
        return sorted(spots, key=lambda s: (s.where, s.color, s.y, s.x))

    def _detail(self, s: "Spot", bins: Dict[int, Tuple[int, int, int, int]]) -> str:
        """holder top / bin edge / floor (see Spot.detail)."""
        if s.where == "table" and self.map.holes:
            xs = [p[0] for p in self.map.holes.values()]
            ys = [p[1] for p in self.map.holes.values()]
            d = 0.6 * self.map.spacing()
            if min(xs) - d <= s.x <= max(xs) + d and min(ys) - d <= s.y <= max(ys) + d:
                return "holder top"
        if s.where.startswith("bin"):
            x1, y1, x2, y2 = self.map.bins[int(s.where.split()[1])]
            lx, hx, ly, hy = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
            out = max(lx - s.x, s.x - hx, ly - s.y, s.y - hy, 0)
            if out > 0.12 * max(hx - lx, hy - ly):       # clearly outside the bin's own box
                s.near = s.where
                return "bin edge"
        return ""

    def find_far_spots(self, img) -> List[Spot]:
        """Coloured blobs OUTSIDE the search area (the floor, the desk at the picture's edge).
        Many are not pills (people, light, cables): they are only CANDIDATES, reported to the person
        only after the VLM confirmed them (robot/senses/scene_vlm.py)."""
        import cv2
        import numpy as np
        pc = self.cfg.get("perception") or {}
        if img is None or not self.map.holes or str(pc.get("search_area", "auto")).lower() == "all":
            return []
        area = self._spot_masks(img.shape)["area"]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        colourful = (sat >= int(pc.get("spot_sat", 90)) + 30) & (val >= 70) & ~area
        r = self.map.radius()
        a_min, a_max = max(30, int(1.2 * r * r)), int(12.0 * r * r)
        out: List[Spot] = []
        names = (("red", (hue < 9) | (hue >= 170)), ("orange", (hue >= 9) & (hue < 21)),
                 ("yellow", (hue >= 21) & (hue < 35)), ("green", (hue >= 35) & (hue < 88)),
                 ("blue", (hue >= 88) & (hue < 131)), ("purple", (hue >= 131) & (hue < 150)),
                 ("pink", (hue >= 150) & (hue < 170)))
        for color, hm in names:
            m = (colourful & hm).astype(np.uint8)
            if int(m.sum()) < a_min:
                continue
            n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, n):
                x, y, w, h, a = (int(v) for v in stats[i])
                if not a_min <= a <= a_max or max(w, h) / max(1, min(w, h)) > 4.0 or a / float(max(1, w * h)) < 0.4:
                    continue
                el, ang = _elongation(lab == i)
                out.append(Spot(where="table", color=color, x=int(cents[i][0]), y=int(cents[i][1]),
                                r=max(4, int(max(w, h) / 2)), area=a, detail="floor", elong=el, angle=ang))
        return sorted(out, key=lambda s: -s.area)[:6]

    def _where(self, x: int, y: int, bins: Dict[int, Tuple[int, int, int, int]]) -> str:
        """The bin whose (widened) box holds the point; where two boxes overlap (the bins stand side by
        side), the bin whose centre is closer (3 Dec: the overlap always counted as bin 1)."""
        inside = [(((x - (x1 + x2) / 2) ** 2 + (y - (y1 + y2) / 2) ** 2), n)
                  for n, (x1, y1, x2, y2) in bins.items() if x1 <= x <= x2 and y1 <= y <= y2]
        return f"bin {min(inside)[1]}" if inside else "table"

    def _near(self, x: int, y: int, bins: Dict[int, Tuple[int, int, int, int]]) -> str:
        """The closest landmark, if close: 'the holder', 'bin 2' or '' (no left/right: the hole
        names follow the camera picture, which may be mirrored for the person at the table)."""
        cands: List[Tuple[float, str]] = []
        if self.map.holes:
            cx, cy = self.map.centre()
            cands.append((((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 / (2.5 * self.map.spacing()), "the holder"))
        for number, (x1, y1, x2, y2) in bins.items():
            dx = max(x1 - x, 0, x - x2)
            dy = max(y1 - y, 0, y - y2)
            size = max(x2 - x1, y2 - y1, 1)
            cands.append((((dx * dx + dy * dy) ** 0.5) / size, f"bin {number}"))
        best = min(cands, default=(9.0, ""))
        return best[1] if best[0] <= 1.0 else ""

    # -- main --
    def look(self, use_vlm: bool = True, source: Any = None, save_as: str = "last_look.png",
             fresh_after: Optional[float] = None, vlm_all: bool = False) -> Scene:
        """The scene now. With the live view running: the live (smoothed) scene, no new photo.

        use_vlm : the VLM names the colour of pills OpenCV is unsure about.
        vlm_all : the VLM names the colour of EVERY pill ("what do you see?").
        fresh_after : (live only) wait for a scene made of pictures newer than this
                      time.monotonic() value, e.g. right after a move.
        """
        if not self.ready:
            raise RuntimeError("The scene is not set up yet. Run:  python main.py setup-scene")
        import cv2
        live = self.live if source is None else None
        if live is not None:
            scene = live.scene(fresh_after=fresh_after)
            img = live.last_frame()
            save_as = ""
        else:
            if source is None and self.frame_source is not None:
                img = self.frame_source()
            else:
                img = grab_frame(self.cfg, source)
            holes, bins, _ = self.measure(img)
            scene = Scene(holes=holes, bins=bins, spots=self.find_spots(img), spots_known=True)
        if use_vlm and img is not None and self.vlm_ok():
            for hole in scene.occupied():
                if not (vlm_all or hole.uncertain or not hole.color):
                    continue
                color = self.vlm_color(img, hole.name)
                scene.used_vlm = True
                hole.vlm_color = color
                if color and (hole.uncertain or not hole.color):
                    hole.color, hole.uncertain = color, False
        if save_as and img is not None:
            try:
                cv2.imwrite(str(self.out_dir / save_as), self.annotate(img, scene))
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not save the annotated picture (%s).", exc)
        return scene

    def annotate(self, img, scene: Optional[Scene] = None):
        """Draw the hole circles, bin boxes and what was detected."""
        import cv2
        out = img.copy()
        r = self.map.radius()
        for name, (x, y) in self.map.holes.items():
            h = scene.hole(name) if scene else None
            label = name if h is None else (
                (h.color or "?") + ("?" if h.uncertain else "") if h.occupied else "empty")
            colour = (0, 200, 0) if not (h and h.uncertain) else (0, 140, 255)
            cv2.circle(out, (x, y), r, colour, 2)
            cv2.putText(out, label, (x - r, y - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(out, label, (x - r, y - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        for number, (x1, y1, x2, y2) in self.map.bins.items():
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 120, 0), 2)
            cv2.putText(out, f"bin {number}", (min(x1, x2), min(y1, y2) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 120, 0), 2)
        for sp in (scene.spots if scene else []):       # pills outside the holder
            cv2.circle(out, (sp.x, sp.y), sp.r + 4, (0, 0, 0), 3)
            cv2.circle(out, (sp.x, sp.y), sp.r + 4, (0, 220, 255), 2)
            cv2.putText(out, sp.color, (sp.x + sp.r + 6, sp.y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(out, sp.color, (sp.x + sp.r + 6, sp.y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 220, 255), 1)
        return out

    def bin_gained(self, before: Scene, after: Scene, bin_: int, color: Optional[str]) -> Optional[bool]:
        """True/False if we can tell that a pill of this colour arrived in the bin, else None."""
        # Best: one more pill of this colour found in the bin (the whole-table search). White
        # pills show well in the black bins, so they count here too; black ones never do.
        if before.spots_known and after.spots_known and color not in (None, "black")                 and len(after.in_bin(bin_, color)) > len(before.in_bin(bin_, color)):
            return True
        # Black bins, a cream table seen through the mesh (reads as orange/yellow in
        # shadow): for these colours the camera cannot tell, so we do not pretend.
        if color in (None, "black", "white", "grey", "orange", "yellow", "brown") \
                or bin_ not in after.bins:
            return None
        need = int(self.cfg["perception"].get("bin_min_pixels", 60))
        gain = after.bins[bin_].get(color, 0) - before.bins.get(bin_, {}).get(color, 0)
        return gain >= need


# ------------------------------------------------------- click-to-set-up ---
def click_points(img, labels: List[str]) -> Optional[List[Tuple[int, int]]]:
    """Show the picture in a window; the user clicks one point per label."""
    import base64
    import tkinter as tk

    import cv2
    h, w = img.shape[:2]
    scale = min(3.0, 1100 / w, 820 / h)                 # fits on a 1080p screen
    big = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    png = base64.b64encode(cv2.imencode(".png", big)[1].tobytes())
    points: List[Tuple[int, int]] = []
    root = tk.Tk()
    root.title("Intuitive Robot - scene setup")
    info = tk.Label(root, font=("Segoe UI", 13), fg="#0a5")
    info.pack(pady=4)
    photo = tk.PhotoImage(data=png)
    canvas = tk.Canvas(root, width=int(w * scale), height=int(h * scale), cursor="crosshair")
    canvas.pack()
    canvas.create_image(0, 0, anchor="nw", image=photo)

    def refresh() -> None:
        if len(points) < len(labels):
            info.config(text=f"Click {len(points) + 1} of {len(labels)}:  {labels[len(points)]}"
                             "      (right click = undo)")
        else:
            root.after(350, root.destroy)

    def on_click(event) -> None:
        if len(points) >= len(labels):
            return
        points.append((int(event.x / scale), int(event.y / scale)))
        canvas.create_oval(event.x - 6, event.y - 6, event.x + 6, event.y + 6,
                           outline="#00d000", width=2, tags=f"p{len(points)}")
        canvas.create_text(event.x + 10, event.y - 10, text=str(len(points)), fill="#00d000",
                           anchor="w", font=("Segoe UI", 12, "bold"), tags=f"p{len(points)}")
        refresh()

    def on_undo(_event) -> None:
        if points:
            canvas.delete(f"p{len(points)}")
            points.pop()
            refresh()

    canvas.bind("<Button-1>", on_click)
    canvas.bind("<Button-3>", on_undo)
    refresh()
    root.mainloop()
    return points if len(points) == len(labels) else None


def draw_grid(img):
    """The camera picture with a labelled pixel grid (for typing positions by hand)."""
    import cv2
    out = img.copy()
    h, w = out.shape[:2]
    for x in range(0, w, 20):
        cv2.line(out, (x, 0), (x, h), (0, 255, 255) if x % 100 == 0 else (90, 90, 90), 1)
        if x % 100 == 0:
            cv2.putText(out, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for y in range(0, h, 20):
        cv2.line(out, (0, y), (w, y), (0, 255, 255) if y % 100 == 0 else (90, 90, 90), 1)
        if y % 100 == 0:
            cv2.putText(out, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return out


def setup_scene(cfg: Dict[str, Any], source: Any = None,
                points: Optional[List[Tuple[int, int]]] = None) -> Eyes:
    """One-time setup: mark the 4 holes and the bins, and store the EMPTY holder."""
    import cv2
    eyes = Eyes(cfg)
    img = grab_frame(cfg, source)
    names = list(cfg["scene"]["holes"])
    n_bins = int(cfg["scene"]["bins"])
    labels = [f"centre of the {n.upper()} hole" for n in names]
    for b in range(1, n_bins + 1):
        labels += [f"BIN {b}: one corner", f"BIN {b}: the opposite corner"]
    if points is None:
        try:
            points = click_points(img, labels)
        except Exception as exc:  # noqa: BLE001  (no window system, tkinter missing, ...)
            grid = eyes.out_dir / "scene_grid.png"
            eyes.out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(grid), draw_grid(img))
            raise RuntimeError(
                f"Could not open the click window ({exc}).\n"
                f"Plan B: open {grid}, read the pixel positions from the grid and run\n"
                f'  python main.py setup-scene --points "x,y x,y x,y ..."\n'
                f"in this order: " + "; ".join(labels)) from exc
    pts = points
    if not pts or len(pts) != len(labels):
        raise RuntimeError(f"Need {len(labels)} points ({'; '.join(labels)}), "
                           f"got {len(pts) if pts else 0}.")
    eyes.map.holes = {n: [int(pts[i][0]), int(pts[i][1])] for i, n in enumerate(names)}
    eyes.map.bins = {}
    for b in range(n_bins):
        (x1, y1), (x2, y2) = pts[len(names) + 2 * b], pts[len(names) + 2 * b + 1]
        eyes.map.bins[b + 1] = [int(x1), int(y1), int(x2), int(y2)]
    eyes.learn_empty(img)
    cv2.imwrite(str(eyes.out_dir / "scene_check.png"), eyes.annotate(img))
    return eyes
