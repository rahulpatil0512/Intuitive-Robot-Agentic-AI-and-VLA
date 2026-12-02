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
class Scene:
    holes: List[Hole] = field(default_factory=list)
    bins: Dict[int, Dict[str, int]] = field(default_factory=dict)   # coloured pixels per bin
    used_vlm: bool = False

    def occupied(self) -> List[Hole]:
        return [h for h in self.holes if h.occupied]

    def hole(self, name: str) -> Optional[Hole]:
        return next((h for h in self.holes if h.name == name), None)

    def describe(self) -> str:
        occ = self.occupied()
        if not occ:
            return "The pill holder is empty."
        parts = [f"a {h.color or 'pill of unknown colour'} pill in the {h.name} hole" for h in occ]
        text = "I see " + _join(parts) + "."
        empty = [h.name for h in self.holes if not h.occupied]
        if empty:
            text += f" The {_join(empty)} hole{' is' if len(empty) == 1 else 's are'} empty."
        return text

    def summary(self) -> Dict[str, Any]:
        return {h.name: (h.color if h.occupied else "empty") + ("?" if h.uncertain else "")
                for h in self.holes}


def _join(parts: List[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


# --------------------------------------------------------- colour (OpenCV) --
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
        "orange": int((col & (h >= 9) & (h < 21)).sum()),
        "yellow": int((col & (h >= 21) & (h < 35)).sum()),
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

    def reference(self):
        """The picture of the EMPTY holder (loaded once)."""
        if not self._ref_loaded:
            import cv2
            self._ref = cv2.imread(str(self.map.empty_image)) if self.map.empty_image.exists() else None
            self._ref_loaded = True
        return self._ref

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
                diff = float(np.abs(px.astype(np.int16) - self._disc(ref, name).astype(np.int16)).mean())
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
            cx, cy = self.map.centre()
            idx = self._mask(img.shape, "_centre", cx, cy, self.map.radius())
            cover = float(np.abs(img[idx].astype(np.int16) - ref[idx].astype(np.int16)).mean())
        return holes, bins, cover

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
            scene = Scene(holes=holes, bins=bins)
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
        return out

    def bin_gained(self, before: Scene, after: Scene, bin_: int, color: Optional[str]) -> Optional[bool]:
        """True/False if we can tell that a pill of this colour arrived in the bin, else None."""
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
