"""A person's hand in the overhead picture: is it in the arm's way, and where does it point?

Why OpenCV and not a hand model
-------------------------------
MediaPipe would need numpy < 2 and an older protobuf than LeRobot 0.7 uses (env robot_v2), so it is
not installed. The scene makes a simple detector reliable enough: the table and the holder are cream
and white, the arm is BLACK (with red and white cables), pills are small. Skin is none of these:

    hand = (looks different from the empty-table picture: summed colour difference > 50)
           AND  (skin colour)  AND  (a big blob over the table)

Skin colour = YCrCb  Cr 136..175, Cb 77..130 (a classic skin range that covers light to dark skin),
plus a little saturation (the cream table is greyish) and not dark. Saturated red (pills, red cables)
has Cr above 175 and is left out; a pill is ~150 px, a hand from above several thousand.
Measured 8 Dec on the 48 recorded episodes (the arm over the holder, no hands): see
`python main.py hand-check --episodes` - it must stay at (nearly) zero detections.

The fingertip is the blob point farthest from where the hand comes in (the picture border, or the
blob's middle); the pointing direction runs from the middle of the blob to the tip.
Nothing here moves the arm: robot/body/hand_guard.py decides what a hand means.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULTS = {"enabled": True, "min_area": 1800, "cr": [136, 175], "cb": [77, 130], "min_sat": 28,
            "min_val": 60, "diff": 50, "holder_margin": 0.7, "holder_min_px": 350,
            "point_near_px": 40, "point_max_px": 120, "point_max_angle": 32}


def hands_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {**DEFAULTS, **(cfg.get("hands") or {})}


@dataclass
class HandSeen:
    area: int                                  # pixels of the hand blob (640x480 picture)
    box: Tuple[int, int, int, int]             # x1, y1, x2, y2
    tip: Tuple[int, int]                       # the fingertip (the point farthest from the base)
    base: Tuple[int, int]                      # where the hand comes from
    centre: Tuple[int, int]
    holder_px: int = 0                         # hand pixels in the holder zone
    in_holder: bool = False
    pointing: bool = False                     # an outstretched finger (the tip sticks out)

    def direction(self) -> Tuple[float, float]:
        dx, dy = self.tip[0] - self.centre[0], self.tip[1] - self.centre[1]
        n = math.hypot(dx, dy) or 1.0
        return dx / n, dy / n


class HandWatch:
    def __init__(self, cfg: Dict[str, Any], eyes: Any) -> None:
        self.c = hands_cfg(cfg)
        self.eyes = eyes
        self.enabled = bool(self.c["enabled"])
        self._kernels: Dict[str, Any] = {}

    # ------------------------------------------------------------- masks --
    def skin_mask(self, img) -> Any:
        import cv2
        import numpy as np
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        cr0, cr1 = self.c["cr"]
        cb0, cb1 = self.c["cb"]
        m = ((ycc[..., 1] >= cr0) & (ycc[..., 1] <= cr1) & (ycc[..., 2] >= cb0) & (ycc[..., 2] <= cb1)
             & (hsv[..., 1] >= self.c["min_sat"]) & (hsv[..., 2] >= self.c["min_val"]))
        return m.astype(np.uint8) * 255

    def _small_ref(self, shape) -> Any:
        """The empty-table picture at the detection size (cached; it changes only with setup-scene)."""
        import cv2
        try:
            ref = self.eyes.reference()
        except Exception:  # noqa: BLE001
            return None
        if ref is None:
            return None
        key = ("ref", id(ref), shape[:2])
        if key not in self._kernels:
            self._kernels = {k: v for k, v in self._kernels.items() if not (isinstance(k, tuple) and k[0] == "ref")}
            self._kernels[key] = cv2.resize(ref, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        return self._kernels[key]

    def _small_area(self, shape) -> Any:
        """Where the table is (the pill search area, grown a little), at the detection size."""
        import cv2
        key = ("area", shape[:2], getattr(self.eyes, "map_version", 0))   # the map can move (align)
        if key not in self._kernels:
            area = None
            try:
                full = self.eyes._spot_masks((480, 640))["area"].astype("uint8") * 255
                full = cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
                area = cv2.resize(full, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            except Exception:  # noqa: BLE001
                area = None
            self._kernels[key] = area
        return self._kernels[key]

    def hand_mask(self, img) -> Any:
        import cv2
        import numpy as np
        m = self.skin_mask(img)
        ref = self._small_ref(img.shape)
        if ref is not None and ref.shape == img.shape:
            # the sum over the colour channels: light skin on the cream table differs by only ~40 in
            # its strongest channel, but ~80 over all three
            diff = np.abs(img.astype(np.int16) - ref.astype(np.int16)).sum(axis=2)
            m &= ((diff > self.c["diff"]).astype(np.uint8) * 255)
        if "open" not in self._kernels:
            self._kernels["open"] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            self._kernels["close"] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._kernels["open"])
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._kernels["close"])

    def holder_box(self, shape) -> Optional[Tuple[int, int, int, int]]:
        m = getattr(self.eyes, "map", None)
        if m is None or not getattr(m, "holes", None):
            return None
        xs = [p[0] for p in m.holes.values()]
        ys = [p[1] for p in m.holes.values()]
        d = int(self.c["holder_margin"] * m.spacing()) + int(m.radius())
        h, w = shape[:2]
        return max(0, min(xs) - d), max(0, min(ys) - d), min(w, max(xs) + d), min(h, max(ys) + d)

    # ------------------------------------------------------------ detect --
    def detect(self, img) -> Optional[HandSeen]:
        """The biggest hand in the picture, or None."""
        if not self.enabled or img is None:
            return None
        import cv2
        import numpy as np
        H, W = img.shape[:2]
        f = 2 if W >= 480 else 1                       # detect at half size (~4 ms instead of ~17 ms)
        small = cv2.resize(img, (W // f, H // f), interpolation=cv2.INTER_AREA) if f > 1 else img
        mask = self.hand_mask(small)
        h, w = mask.shape[:2]
        scale = (w * h) / (640 * 480)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return None
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < self.c["min_area"] * scale:
            return None
        blob = (labels == k)
        area_mask = self._small_area(mask.shape)
        if area_mask is not None and int((blob & area_mask).sum()) < 0.5 * self.c["min_area"] * scale:
            return None                                # not over the table (8 Dec: one find above it)
        ys, xs = np.nonzero(blob)
        x1, y1 = int(stats[k, cv2.CC_STAT_LEFT]), int(stats[k, cv2.CC_STAT_TOP])
        x2, y2 = x1 + int(stats[k, cv2.CC_STAT_WIDTH]), y1 + int(stats[k, cv2.CC_STAT_HEIGHT])
        centre = (int(cents[k][0]), int(cents[k][1]))
        edge = 12
        at_edge = (xs < edge) | (xs >= w - edge) | (ys < edge) | (ys >= h - edge)
        base = (int(xs[at_edge].mean()), int(ys[at_edge].mean())) if at_edge.any() else centre
        d2 = (xs - base[0]) ** 2 + (ys - base[1]) ** 2
        i = int(np.argmax(d2))
        tip = (int(xs[i]), int(ys[i]))
        # an outstretched finger: the tip sticks out well beyond the blob's typical size
        mean_r = float(np.sqrt(((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2).mean()))
        tip_r = math.hypot(tip[0] - centre[0], tip[1] - centre[1])
        seen = HandSeen(area=int(area * f * f), box=(x1 * f, y1 * f, x2 * f, y2 * f),
                        tip=(tip[0] * f, tip[1] * f), base=(base[0] * f, base[1] * f),
                        centre=(centre[0] * f, centre[1] * f), pointing=tip_r > 1.35 * mean_r)
        hb = self.holder_box(img.shape)
        if hb is not None:
            hx1, hy1, hx2, hy2 = (v // f for v in hb)
            seen.holder_px = int(blob[hy1:hy2, hx1:hx2].sum()) * f * f
            seen.in_holder = seen.holder_px >= self.c["holder_min_px"]
        return seen

    # ---------------------------------------------------------- pointing --
    def pointed(self, hand: HandSeen, targets: Sequence[Tuple[str, int, int]]) -> Optional[str]:
        """The target (key, x, y) the finger points at: very near the tip, or ahead of it in the
        pointing direction (within point_max_px and point_max_angle). None if nothing fits."""
        if hand is None or not targets:
            return None
        dx, dy = hand.direction()
        best, best_score = None, 1e9
        for key, x, y in targets:
            vx, vy = x - hand.tip[0], y - hand.tip[1]
            d = math.hypot(vx, vy)
            if d <= self.c["point_near_px"]:
                score = d
            elif d <= self.c["point_max_px"] and hand.pointing:
                cos = (vx * dx + vy * dy) / (d or 1.0)
                ang = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
                if ang > self.c["point_max_angle"]:
                    continue
                score = d * (1.0 + ang / 30.0)
            else:
                continue
            if score < best_score:
                best, best_score = key, score
        return best


def draw_hand(img, hand: Optional[HandSeen], label: str = "") -> None:
    """The hand's box, tip and pointing ray on a picture (live window, hand-check)."""
    if hand is None:
        return
    import cv2
    col = (60, 60, 255) if hand.in_holder else (255, 200, 0)
    cv2.rectangle(img, hand.box[:2], hand.box[2:], col, 2)
    cv2.circle(img, hand.tip, 6, (255, 255, 255), -1)
    cv2.circle(img, hand.tip, 6, col, 2)
    if hand.pointing:
        dx, dy = hand.direction()
        end = (int(hand.tip[0] + dx * 60), int(hand.tip[1] + dy * 60))
        cv2.arrowedLine(img, hand.tip, end, col, 2, tipLength=0.3)
    text = label or ("hand in the way" if hand.in_holder else "hand")
    cv2.putText(img, text, (hand.box[0], max(14, hand.box[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(img, text, (hand.box[0], max(14, hand.box[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)


def episode_check(cfg: Dict[str, Any], eyes: Any, videos: List[str], every: int = 10) -> Dict[str, Any]:
    """False alarms on recorded episodes (no hands in them): how many frames show a 'hand'."""
    import cv2
    hw = HandWatch(cfg, eyes)
    n = hits = holder_hits = 0
    worst: List[Tuple[int, str, int]] = []
    for v in videos:
        cap = cv2.VideoCapture(v)
        i = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % every == 0:
                ok, img = cap.retrieve()
                if ok:
                    if img.shape[:2] != (480, 640):
                        img = cv2.resize(img, (640, 480))
                    n += 1
                    hand = hw.detect(img)
                    if hand is not None:
                        hits += 1
                        holder_hits += int(hand.in_holder)
                        worst.append((hand.area, v, i))
            i += 1
        cap.release()
    worst.sort(reverse=True)
    return {"frames": n, "hand_frames": hits, "in_holder_frames": holder_hits,
            "rate_pct": round(100.0 * hits / max(1, n), 2), "worst": worst[:5]}


def live_check(cfg: Dict[str, Any], eyes: Any, seconds: float = 30.0, out_dir: Any = None) -> int:
    """Calibrate with your hands (nothing moves; the robot app must NOT be running - it owns the
    camera): for `seconds`, show your hand over the table, point at pills, put it over the holder.
    Prints what is seen ~3 times a second and saves annotated pictures (one per second with a hand)."""
    import time as _time
    from pathlib import Path

    import cv2
    from robot.config import resolve
    hw = HandWatch(cfg, eyes)
    out = Path(out_dir) if out_dir else resolve("outputs") / "hand_check"
    out.mkdir(parents=True, exist_ok=True)
    cam = cfg["cameras"].get("overhead_index", 0)
    cap = cv2.VideoCapture(int(cam), cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[ERROR] could not open camera {cam} (is the robot app running?)")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    targets = [(k, int(x), int(y)) for k, (x, y) in eyes.map.holes.items()]
    targets += [(f"bin {n}", int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)) for n, b in eyes.map.bins.items()]
    t_end, last_print, last_save, seen = _time.monotonic() + seconds, 0.0, 0.0, 0
    print(f"Looking for hands for {seconds:.0f} s. Pictures go to {out}")
    try:
        while _time.monotonic() < t_end:
            ok, img = cap.read()
            if not ok:
                continue
            if img.shape[:2] != (480, 640):
                img = cv2.resize(img, (640, 480))
            hand = hw.detect(img)
            now = _time.monotonic()
            if now - last_print > 0.33:
                last_print = now
                if hand is None:
                    print("  no hand")
                else:
                    key = hw.pointed(hand, targets)
                    print(f"  hand {hand.area} px, tip {hand.tip}, over the holder: {hand.in_holder}, "
                          f"pointing at: {key or '-'}")
            if hand is not None and now - last_save > 1.0:
                last_save = now
                seen += 1
                pic = img.copy()
                draw_hand(pic, hand, f"-> {hw.pointed(hand, targets) or '?'}")
                cv2.imwrite(str(out / f"hand_{seen:03d}.png"), pic)
    finally:
        cap.release()
    print(f"Saved {seen} picture(s) with a hand. Tune hands.cr / hands.cb / hands.min_area in config.yaml "
          "if your hand is not found, or something else is.")
    return 0
