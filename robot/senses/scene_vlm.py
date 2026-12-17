"""The robot understands the WHOLE scene: OpenCV finds, the vision-language model (VLM) checks.

Why two parts (measured 7 Dec on the real overhead picture)
-----------------------------------------------------------
* OpenCV (robot/senses/perception.py) is fast (~5 ms) and exact in pixels: which hole holds a pill,
  where a coloured blob lies, how long it is (a capsule on its side looks long = "lying").
  It cannot tell a pill from a red cable plug or a pen cap.
* The VLM (qwen2.5vl:7b in Ollama, on this PC) asked about the WHOLE 640x480 picture invented
  marks and colours (a pill is only ~15 pixels). Asked about a CLOSE-UP of one candidate
  ("what is inside the yellow square?") it reliably tells "red capsule pill" from "cable" or
  "nothing" (~3 s per question on the 2080 Ti). Its colours and poses were not reliable.

So: OpenCV proposes every candidate with its place, colour and pose; the VLM checks the ones that
matter (anything outside the holes) once - "is this really a pill, or what is it?". Candidates
outside the white board (the floor, the desk) are only reported after the VLM said "pill".
Answers are cached by position, so a pill that lies still is asked about once.

Nothing here moves the arm. The VLM only runs while the arm rests (vlm.pause_while_arm_moves).
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

CHECK_SYSTEM = ("Describe the small object inside the yellow square. Reply with JSON: "
                '{"object": "<what it is, e.g. red capsule pill, blue capsule pill, cable, shadow, '
                'screw, nothing>"}')
CHECK_USER = "What is inside the yellow square?"
_NOT_PILL = ("nothing", "shadow", "cable", "wire", "reflection", "light", "screw", "tape", "paper",
             "hand", "finger", "plug", "pen", "label", "sticker", "text", "line", "edge", "hole")


@dataclass
class Thing:
    """One pill the robot knows about."""
    color: str
    on: str                       # hole | holder top | bin 1 | bin 2 | bin edge | table | floor
    pose: str = "unsure"          # standing | lying | unsure
    hole: str = ""                # the hole name when on == "hole"
    where: str = ""               # words for the person: "in the top left hole", "on top of the holder"
    x: int = -1
    y: int = -1
    checked: str = ""             # what the VLM said ("" = not asked)
    angle: Optional[float] = None  # long axis in the picture (degrees) - for a lying pill

    @property
    def pickable(self) -> bool:
        """The arm learned to pick standing pills from the holes only (see the model's skills)."""
        return self.on == "hole" and bool(self.hole)

    def words(self) -> str:
        lying = " lying" if self.pose == "lying" and self.on not in ("hole", "bin 1", "bin 2", "bin 3") else ""
        return f"a {self.color} pill{lying} {self.where}".strip()


@dataclass
class SceneReading:
    things: List[Thing] = field(default_factory=list)
    others: List[str] = field(default_factory=list)   # what non-pills the VLM found ("a cable")
    t: float = 0.0
    seconds: float = 0.0
    used_vlm: bool = False
    rejected: int = 0                                  # candidates the VLM said are not pills

    def pills(self) -> List[Thing]:
        return list(self.things)

    def in_holder(self) -> List[Thing]:
        return [t for t in self.things if t.on == "hole"]

    def elsewhere(self) -> List[Thing]:
        return [t for t in self.things if t.on != "hole"]

    def key(self) -> Tuple:
        """What the person would call 'the same table' (for: has anything changed?)."""
        return tuple(sorted((t.on, t.hole, t.color) for t in self.things))


def _join(parts: List[str]) -> str:
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


_NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def spot_on(spot: Any) -> str:
    if spot.detail in ("holder top", "bin edge", "floor"):
        return spot.detail
    return spot.where if spot.where.startswith("bin") else "table"


def reading_from_scene(scene: Any, far: Optional[List[Any]] = None) -> SceneReading:
    """OpenCV's scene -> things (holes first). `far` = floor candidates ALREADY confirmed."""
    things: List[Thing] = []
    for h in scene.holes:
        if h.occupied:
            things.append(Thing(color=h.color or "unknown-colour", on="hole", pose="standing", hole=h.name,
                                where=f"in the {h.name} hole"))
    for s in list(scene.spots) + list(far or []):
        if getattr(s, "checked", "") and not _is_pill(s.checked):
            continue
        things.append(Thing(color=s.color, on=spot_on(s), pose=s.pose, x=s.x, y=s.y, where=s.place(),
                            checked=getattr(s, "checked", ""), angle=getattr(s, "angle", None)))
    return SceneReading(things=things, t=time.time())


def _is_pill(answer: str) -> bool:
    a = (answer or "").lower()
    if any(w in a for w in ("pill", "capsule", "tablet", "medicine")):
        return True
    return not any(w in a for w in _NOT_PILL) and a not in ("", "unknown")


def describe(reading: SceneReading) -> str:
    """Words for the person: the holder first, then everything elsewhere."""
    if not reading.things:
        return "I don't see any pills on the table."
    holder, elsewhere = reading.in_holder(), reading.elsewhere()
    parts = []
    if holder:
        parts.append(f"The holder has {counted(holder)}.")
    else:
        parts.append("The holder is empty.")
    by_place: Dict[str, List[Thing]] = {}
    for t in elsewhere:
        lying = " lying" if t.pose == "lying" and t.on in ("table", "holder top", "floor", "bin edge") else ""
        by_place.setdefault(t.where + "|" + lying, []).append(t)
    bits = []
    for key, ts in by_place.items():
        where, lying = key.split("|")
        bits.append(f"{counted(ts)}{lying} {where}")
    if bits:
        parts.append(("There is " if len(elsewhere) == 1 else "There are ") + _join(bits) + "."
                     if not holder else "Also " + _join(bits) + ".")
    return " ".join(parts)


def counted(things: List[Thing]) -> str:
    """'one red pill' | 'two red pills' | 'a red and a blue pill' | 'two red and one blue pill'"""
    counts: Dict[str, int] = {}
    for t in things:
        counts[t.color] = counts.get(t.color, 0) + 1
    if len(counts) == 1:
        (c, n), = counts.items()
        return f"{'a' if n == 1 else _NUM.get(n, n)} {c} pill{'s' if n != 1 else ''}"
    if all(n == 1 for n in counts.values()):
        return _join([f"a {c}" for c in counts]) + " pill"
    return _join([(f"a {c} pill" if n == 1 else f"{_NUM.get(n, n)} {c} pills") for c, n in counts.items()])


class SceneReader:
    """OpenCV candidates + VLM checks = SceneReading. Thread-safe; keeps the newest reading."""

    def __init__(self, cfg: Dict[str, Any], vlm: Any, eyes: Any) -> None:
        self.cfg, self.vlm, self.eyes = cfg, vlm, eyes
        self.latest: Optional[SceneReading] = None
        self._lock = threading.Lock()
        self._busy = threading.Lock()
        self._cache: Dict[Tuple[int, int, str], str] = {}     # (x//12, y//12, colour) -> VLM answer
        self.listeners: List[Callable[[SceneReading], None]] = []
        sc = cfg.get("scene") or {}
        self.check_with_vlm = bool(sc.get("check_with_vlm", True))
        self.floor = bool(sc.get("look_beyond_table", True))

    # -------------------------------------------------------------- picture --
    def cv_scene(self, img):
        from robot.senses.perception import Scene
        holes, bins, _ = self.eyes.measure(img)
        return Scene(holes=holes, bins=bins, spots=self.eyes.find_spots(img), spots_known=True)

    def picture(self) -> tuple:
        """(BGR picture, OpenCV scene) now: the live eyes' smoothed scene if they run."""
        live = getattr(self.eyes, "live", None)
        if live is not None:
            img = live.last_frame()
            if img is None:
                return None, None
            # the live (smoothed) scene only when it is settled and not paused; else a fresh look
            # (7 Dec: the live eyes were paused from the start and the greeting said "no pills")
            ready = getattr(live, "ready", lambda: True)()
            if getattr(live, "paused", "") == "holder covered" or not ready:   # arm busy: the last calm scene
                return img, self.cv_scene(img)
            sc = live.scene(timeout=0.0)
            if not getattr(sc, "spots_known", False):
                sc = self.cv_scene(img)
            return img, sc
        src = getattr(self.eyes, "frame_source", None)
        if src is not None:
            img = src()
        else:
            from robot.senses.perception import grab_frame
            img = grab_frame(self.cfg)
        return img, (self.cv_scene(img) if img is not None else None)

    # ------------------------------------------------------------- one look --
    def read(self, img=None, scene=None, use_vlm: bool = True) -> SceneReading:
        t0 = time.monotonic()
        if img is None:
            img, scene = self.picture()
        elif scene is None:
            scene = self.cv_scene(img)
        if img is None or scene is None:
            return self.latest or SceneReading(t=time.time())
        far: List[Any] = []
        vlm_on = use_vlm and self.check_with_vlm and self.vlm is not None and self.eyes.vlm_ok()
        rejected, others, used = 0, [], False
        import contextlib
        # only VLM reads take the lock: a quick OpenCV look never waits behind a 3 s VLM question
        with (self._busy if vlm_on else contextlib.nullcontext()):
            for s in scene.spots:                         # on the board: shown unless the VLM says "no"
                # no new VLM question: still use what it said before (a rejected reflection stays out)
                ans = self._check(img, s) if vlm_on else self._cache.get((s.x // 12, s.y // 12, s.color), "")
                used |= bool(ans)
                s.checked = ans
                if ans and not _is_pill(ans):
                    rejected += 1
                    others.append(ans)
            if self.floor and vlm_on:                    # beyond the board: shown only if the VLM says "pill"
                for s in self.eyes.find_far_spots(img):
                    ans = self._check(img, s)
                    used |= bool(ans)
                    s.checked = ans
                    if _is_pill(ans):
                        far.append(s)
        reading = reading_from_scene(scene, far)
        reading.used_vlm, reading.rejected = used, rejected
        reading.others = sorted(set(o for o in others if o and o != "nothing"))[:4]
        reading.seconds = round(time.monotonic() - t0, 2)
        with self._lock:
            self.latest = reading
        for fn in list(self.listeners):
            try:
                fn(reading)
            except Exception:  # noqa: BLE001
                log.exception("scene listener failed")
        return reading

    def read_async(self, use_vlm: bool = True, done: Optional[Callable[[SceneReading], None]] = None) -> bool:
        if self._busy.locked():
            return False

        def go() -> None:
            try:
                r = self.read(use_vlm=use_vlm)
                if done is not None:
                    done(r)
            except Exception:  # noqa: BLE001
                log.exception("scene reading failed")
        threading.Thread(target=go, daemon=True, name="scene-read").start()
        return True

    def start_auto(self, busy: Callable[[], bool], period_s: float = 3.0) -> Callable[[], None]:
        """Keep the reading fresh: while the arm rests, look again whenever OpenCV's table changed
        (a pill was dropped, moved, taken away). New candidates get their one VLM check. Returns stop()."""
        stop = threading.Event()

        def key_of(sc) -> tuple:
            return (tuple(sorted((h.name, h.color or "") for h in sc.holes if h.occupied)),
                    tuple(sorted((s.where, s.color, s.x // 25, s.y // 25) for s in sc.spots)))

        def loop() -> None:
            last = None
            while not stop.wait(period_s):
                try:
                    if busy():
                        continue
                    img, sc = self.picture()
                    if img is None or sc is None:
                        continue
                    k = key_of(sc)
                    if k != last or self.latest is None:
                        self.read(img, sc)
                        last = k
                except Exception:  # noqa: BLE001
                    log.exception("scene auto-read failed")
        threading.Thread(target=loop, daemon=True, name="scene-auto").start()
        return stop.set

    def confirmed(self, spot) -> bool:
        """The VLM said this candidate IS a pill (or there is no VLM check at all)."""
        if not self.check_with_vlm or self.vlm is None:
            return True
        try:
            if not self.eyes.vlm_ok():          # VLM down: nothing would ever be checked
                return True
        except Exception:
            pass
        return _is_pill(self._cache.get((spot.x // 12, spot.y // 12, spot.color), ""))

    def rejected(self, spot) -> bool:
        """The VLM already said this candidate is NOT a pill (a reflection, a cable, the bin's mesh).
        17 Dec: the app's table panel and picture leave such finds out, also in the bins."""
        ans = self._cache.get((spot.x // 12, spot.y // 12, spot.color), "")
        return bool(ans) and not _is_pill(ans)

    def _check(self, img, spot) -> str:
        """Ask the VLM about one candidate (cached by position and colour)."""
        key = (spot.x // 12, spot.y // 12, spot.color)
        if key in self._cache:
            return self._cache[key]
        if not self.eyes.vlm_ok():
            return ""
        import cv2
        h, w = img.shape[:2]
        half = 56
        x0, y0 = max(0, spot.x - half), max(0, spot.y - half)
        crop = img[y0:min(h, spot.y + half), x0:min(w, spot.x + half)].copy()
        if crop.size == 0:
            return ""
        scale = 336.0 / max(crop.shape[:2])
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        cx, cy = int((spot.x - x0) * scale), int((spot.y - y0) * scale)
        q = int(max(30, 2.2 * spot.r * scale))
        cv2.rectangle(crop, (cx - q, cy - q), (cx + q, cy + q), (0, 230, 255), 2)
        ok, png = cv2.imencode(".png", crop)
        answer = self.vlm.chat_json(CHECK_SYSTEM, CHECK_USER, [png.tobytes()]) if ok else None
        text = str((answer or {}).get("object") or "").strip().lower()
        if text:
            self._cache[key] = text
        return text
