"""The robot's eyes: overhead camera -> which pill is in which hole.

Two independent "viewers" check every hole:
  1. OpenCV: compares the hole with a stored picture of the EMPTY holder and
     measures the colour. Fast and always the same.
  2. The VLM (vision-language model in Ollama): looks at a close-up of the hole
     and names what it sees. Knows colours OpenCV has no rule for.
If they disagree, the hole is marked "uncertain" and the agent asks the user
before the arm moves.
"""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from robot.config import resolve
from robot.language import canon_color

log = logging.getLogger(__name__)

VLM_SYSTEM = ("You look at a close-up photo taken from above. It shows ONE round hole of a white "
              "plastic pill holder. A pill is a coloured cylinder standing in the hole. "
              "Reply with ONE JSON object and nothing else: "
              '{"pill": true or false, "color": "<one simple colour word, or none>"}')
VLM_USER = "Is there a pill in the hole? If yes, what colour is the pill?"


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

    def radius(self) -> int:
        pts = list(self.holes.values())
        dists = [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
                 for i, a in enumerate(pts) for b in pts[i + 1:]]
        spacing = min(dists) if dists else 80.0
        return max(4, int(spacing * float(self.cfg["perception"].get("hole_radius_factor", 0.16))))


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
class Eyes:
    def __init__(self, cfg: Dict[str, Any], vlm: Any = None, frame_source: Any = None) -> None:
        """frame_source: optional function returning the newest BGR overhead picture.

        Used by the v2 runtime: the robot owns the cameras (only one program may
        open a camera on Windows), so the eyes take its pictures instead of
        opening camera 0 themselves.
        """
        self.cfg, self.vlm = cfg, vlm
        self.frame_source = frame_source
        self.map = SceneMap(cfg)
        self.ready = self.map.load()
        self.out_dir = self.map.path.parent

    # -- helpers --
    def _disc(self, img, name: str):
        import numpy as np
        x, y = self.map.holes[name]
        r = self.map.radius()
        h, w = img.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        return img[(xx - x) ** 2 + (yy - y) ** 2 <= r * r]

    def _crop_png(self, img, name: str) -> bytes:
        import cv2
        x, y = self.map.holes[name]
        half = int(self.map.radius() * 2.4)
        h, w = img.shape[:2]
        crop = img[max(0, y - half):min(h, y + half), max(0, x - half):min(w, x + half)]
        crop = cv2.resize(crop, (336, 336), interpolation=cv2.INTER_CUBIC)
        return cv2.imencode(".png", crop)[1].tobytes()

    def learn_empty(self, img) -> None:
        """Remember how every hole looks when it is empty."""
        import cv2
        for name in self.map.holes:
            px = self._disc(img, name)
            self.map.empty[name] = [float(c) for c in px.mean(axis=0)]
        cv2.imwrite(str(self.map.empty_image), img)
        self.map.save()
        self.ready = True

    # -- main --
    def look(self, use_vlm: bool = True, source: Any = None, save_as: str = "last_look.png") -> Scene:
        if not self.ready:
            raise RuntimeError("The scene is not set up yet. Run:  python main.py setup-scene")
        import cv2
        import numpy as np
        if source is None and self.frame_source is not None:
            img = self.frame_source()
        else:
            img = grab_frame(self.cfg, source)
        thr = float(self.cfg["perception"].get("occupied_diff", 22))
        ref = cv2.imread(str(self.map.empty_image)) if self.map.empty_image.exists() else None
        if ref is not None and ref.shape != img.shape:
            ref = None
        scene = Scene()
        vlm_ok = bool(use_vlm and self.vlm is not None and getattr(self.vlm, "enabled", False))
        for name in self.map.holes:
            px = self._disc(img, name)
            if ref is not None:
                diff = float(np.abs(px.astype(int) - self._disc(ref, name).astype(int)).mean())
            elif name in self.map.empty:
                diff = float(np.abs(px.mean(axis=0) - np.array(self.map.empty[name])).mean())
            else:
                diff = -1.0
            cv_color, share = dominant(classify_pixels(px))
            if diff >= 0:
                cv_occ = diff > thr
            else:                               # no reference: coloured or black = pill
                cv_occ = cv_color not in ("white", "grey") and share > 0.35
            hole = Hole(name=name, occupied=cv_occ, cv_color=cv_color if cv_occ else None, diff=diff)
            hole.color = hole.cv_color
            if cv_occ and cv_color in ("white", "grey"):
                hole.uncertain = True           # pale pill on a white holder: not reliable

            answer = self.vlm.chat_json(VLM_SYSTEM, VLM_USER, [self._crop_png(img, name)]) if vlm_ok else None
            if isinstance(answer, dict):
                scene.used_vlm = True
                v_occ = bool(answer.get("pill"))
                v_color = canon_color(answer.get("color")) if v_occ else None
                hole.vlm_color = v_color
                if v_occ != cv_occ:
                    # Occupied or not: trust the measurement when it is clear, else flag it.
                    clear = diff >= 0 and (diff > 1.6 * thr or diff < 0.5 * thr)
                    hole.occupied = cv_occ if clear else (cv_occ or v_occ)
                    hole.uncertain = not clear
                    if hole.occupied and not hole.color:
                        hole.color = v_color
                elif v_occ:
                    if v_color and v_color != cv_color:
                        strong = cv_color not in ("white", "grey", "black") and share > 0.5
                        hole.color = cv_color if strong else v_color
                        hole.uncertain = True
                    else:
                        hole.uncertain = False
            scene.holes.append(hole)

        for number, (x1, y1, x2, y2) in self.map.bins.items():
            box = img[min(y1, y2):max(y1, y2), min(x1, x2):max(x1, x2)].reshape(-1, 3)
            scene.bins[number] = {k: v for k, v in classify_pixels(box).items()
                                  if k not in ("black", "white", "grey")}
        if save_as:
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
