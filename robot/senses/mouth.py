"""The mouth (Phase 4): one speech queue for everybody, with priorities.

Brain, hands and eyes all talk through it. say() never blocks: the sentence is queued and a
thread speaks it. Priorities: SAFETY ("I stopped.") before NORMAL (answers, progress) before
LOW (scene announcements).

  * interrupt(): the person started talking (barge-in): the current sentence stops at once,
    queued announcements are dropped. Answers and progress reports stay queued.
  * hold(): while it returns True (the person is talking), no NEW sentence is started.
  * say_now(): a safety message: it interrupts whatever is being said and goes first.
  * recent(): what the robot said in the last seconds (the ears use it to ignore the robot's
    own voice).
"""
from __future__ import annotations

import heapq
import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

SAFETY, NORMAL, LOW = 0, 1, 2


@dataclass
class Ticket:
    text: str
    priority: int = NORMAL
    meta: Dict[str, Any] = field(default_factory=dict)
    t_queued: float = 0.0
    t_start: Optional[float] = None          # taken from the queue (the voice starts making the sound)
    t_audio: Optional[float] = None          # the sound really began (after Kokoro made it)
    t_end: Optional[float] = None
    interrupted: bool = False
    dropped: bool = False
    done: threading.Event = field(default_factory=threading.Event)


class Mouth:
    SAFETY, NORMAL, LOW = SAFETY, NORMAL, LOW

    def __init__(self, voice: Any, on_start: Optional[Callable[[Ticket], None]] = None,
                 on_end: Optional[Callable[[Ticket], None]] = None,
                 hold: Optional[Callable[[], bool]] = None, hold_max_s: float = 8.0) -> None:
        self.voice = voice
        self.on_start, self.on_end = on_start, on_end
        self.hold = hold or (lambda: False)
        self.hold_max_s = float(hold_max_s)
        self._heap: List[Tuple[int, int, Ticket]] = []
        self._count = itertools.count()
        self._cond = threading.Condition()
        self._current: Optional[Ticket] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_end = 0.0
        self.lines: List[str] = []                     # everything said (tests, the live window)
        self._said: List[Tuple[float, str]] = []       # (time it ended or started, text)
        self._spans: List[Tuple[float, float, str]] = []   # (start, end, text) of every spoken sentence
        self._cut: Optional[Tuple[float, Ticket]] = None   # the sentence the last barge-in cut off

    # ----------------------------------------------------------- control --
    def start(self) -> "Mouth":
        self._thread = threading.Thread(target=self._loop, name="mouth", daemon=True)
        self._thread.start()
        return self

    def stop(self, wait_s: float = 0.0) -> None:
        if wait_s:
            self.wait_quiet(wait_s)
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._stop_voice()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._voice_call("close")

    def say(self, text: str, priority: int = NORMAL, meta: Optional[Dict[str, Any]] = None) -> Ticket:
        t = Ticket(text=str(text), priority=int(priority), meta=dict(meta or {}), t_queued=time.monotonic())
        if not t.text.strip():
            t.done.set()
            return t
        with self._cond:
            heapq.heappush(self._heap, (t.priority, next(self._count), t))
            self._cond.notify_all()
        if t.priority != SAFETY:
            # start making the sound now (Kokoro, CPU) so it can play the moment it is its turn.
            # Safety sentences are made directly: never queued behind other sounds.
            self._voice_call("prepare", t.text)
        return t

    def _voice_call(self, name: str, *args: Any) -> None:
        fn = getattr(self.voice, name, None)
        if fn is not None:
            try:
                fn(*args)
            except Exception:  # noqa: BLE001
                log.exception("voice.%s failed", name)

    def say_now(self, text: str, meta: Optional[Dict[str, Any]] = None) -> Ticket:
        """Safety message: stop the current sentence (unless it is a safety one), drop queued
        progress/announcements (they are out of date now), speak this first."""
        with self._cond:
            cur = self._current
            keep = [(p, n, t) for p, n, t in self._heap if p == SAFETY]
            gone = [t for p, n, t in self._heap if p != SAFETY]
            for t in gone:
                t.dropped = True
                t.done.set()
            self._heap = keep
            heapq.heapify(self._heap)
        for t in gone:
            self._voice_call("forget", t.text)
        if cur is not None and cur.priority != SAFETY:
            cur.interrupted = True
            self._stop_voice()
        return self.say(text, SAFETY, meta)

    def interrupt(self) -> bool:
        """Barge-in: stop the sentence being spoken now; drop queued announcements."""
        with self._cond:
            cur = self._current
            gone = [t for p, n, t in self._heap if p == LOW]
            for t in gone:
                t.dropped = True
                t.done.set()
            self._heap = [(p, n, t) for p, n, t in self._heap if p != LOW]
            heapq.heapify(self._heap)
        for t in gone:
            self._voice_call("forget", t.text)
        if cur is None or cur.priority == SAFETY:
            return False
        cur.interrupted = True
        self._cut = (time.monotonic(), cur)
        self._stop_voice()
        return True

    def repeat_interrupted(self, max_age_s: float = 10.0) -> bool:
        """The barge-in was not the person after all (too short, the robot's own voice, noise):
        say the cut sentence again, before the other waiting sentences. Once per sentence."""
        with self._cond:
            cut, self._cut = self._cut, None
            if cut is None or time.monotonic() - cut[0] > max_age_s or cut[1].meta.get("repeat"):
                return False
            old = cut[1]
            t = Ticket(text=old.text, priority=old.priority, meta={**old.meta, "repeat": True, "latency": False},
                       t_queued=time.monotonic())
            heapq.heappush(self._heap, (t.priority, -next(self._count), t))   # first of its priority
            self._cond.notify_all()
        self._voice_call("prepare", t.text)
        return True

    def channel(self, priority: int) -> "_Channel":
        """An object with .say(text) that speaks with this priority (e.g. for the announcer)."""
        return _Channel(self, priority)

    # ------------------------------------------------------------ status --
    def is_talking(self, tail_s: float = 0.4) -> bool:
        with self._cond:
            busy = self._current is not None
        return busy or time.monotonic() - self.last_end < tail_s

    def busy(self) -> bool:
        with self._cond:
            return self._current is not None or bool(self._heap)

    def recent(self, seconds: float = 15.0) -> List[str]:
        now = time.monotonic()
        with self._cond:
            texts = [s for t, s in self._said if now - t <= seconds]
            if self._current is not None:
                texts.append(self._current.text)
            for _, _, t in self._heap:
                texts.append(t.text)
        return texts

    def spoken_between(self, t0: float, t1: float, tail_s: float = 1.0) -> List[str]:
        """The sentences the robot was saying between t0 and t1 (monotonic). tail_s: the room
        echo and Whisper's cut can make the end of a sentence arrive a little later."""
        with self._cond:
            out = [s for a, b, s in self._spans if a <= t1 and b + tail_s >= t0]
            cur = self._current
            if cur is not None and cur.t_start is not None and cur.t_start <= t1:
                out.append(cur.text)
        return out

    def current(self) -> Optional[str]:
        with self._cond:
            return self._current.text if self._current is not None else None

    def wait_quiet(self, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.busy():
                return True
            time.sleep(0.02)
        return False

    # -------------------------------------------------------------- loop --
    def _stop_voice(self) -> None:
        stop = getattr(self.voice, "stop", None)
        if stop is not None:
            try:
                stop()
            except Exception:  # noqa: BLE001
                log.exception("voice.stop failed")

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                while not self._heap and not self._stop.is_set():
                    self._cond.wait(0.2)
                if self._stop.is_set():
                    return
            # The person is talking: do not start a new sentence (safety messages excepted).
            t_hold = time.monotonic()
            while self.hold() and time.monotonic() - t_hold < self.hold_max_s and not self._stop.is_set():
                with self._cond:
                    if self._heap and self._heap[0][0] == SAFETY:
                        break
                time.sleep(0.05)
            with self._cond:
                if not self._heap:
                    continue
                _, _, t = heapq.heappop(self._heap)
                self._current = t
            t.t_start = time.monotonic()
            try:
                if self.on_start is not None:
                    self.on_start(t)
            except Exception:  # noqa: BLE001
                log.exception("mouth on_start failed")
            try:
                self.voice.say(t.text)
            except Exception:  # noqa: BLE001
                log.exception("speaking failed")
            t.t_end = time.monotonic()
            began = getattr(self.voice, "audio_started", None)
            if isinstance(began, (int, float)) and t.t_start <= began <= t.t_end:
                t.t_audio = float(began)
            with self._cond:
                self._current = None
                self.last_end = t.t_end
                self.lines.append(t.text)
                self._said.append((t.t_end, t.text))
                self._said = [(x, s) for x, s in self._said if t.t_end - x < 60]
                self._spans.append((t.t_start, t.t_end, t.text))
                self._spans = [x for x in self._spans if t.t_end - x[1] < 60]
            try:
                if self.on_end is not None:
                    self.on_end(t)
            except Exception:  # noqa: BLE001
                log.exception("mouth on_end failed")
            t.done.set()


class _Channel:
    def __init__(self, mouth: Mouth, priority: int) -> None:
        self.mouth, self.priority = mouth, priority

    def say(self, text: str) -> None:
        self.mouth.say(text, self.priority)


def say_safety(voice: Any, text: str) -> None:
    """Speak a safety message with the voice we have: Mouth -> say_now, anything else -> say."""
    fn = getattr(voice, "say_now", None)
    (fn or voice.say)(text)
