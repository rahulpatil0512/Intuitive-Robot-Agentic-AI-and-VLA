"""One running session (Phase 4): ears, brain, hands, eyes and mouth at the same time.

    keyboard / ears --submit()--> [quick commands: stop, wait, continue]  (at once, no LLM)
                                      |
                                      v
                              input queue --> brain thread (agent.handle, one sentence at a time)
                                                   | plans
                                                   v
                                          hands thread (task queue -> arm)
    everybody speaks through the mouth thread (priorities, barge-in)

Nothing blocks anything else: while the LLM thinks, the arm keeps moving; while the arm
moves, the brain answers. "stop" never waits for the LLM: it is decided from the text at
once (robot/senses/ears.py quick_command) and goes straight to the hands. Plans that were still
being made when you said stop are thrown away (stop epoch).
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Dict, List, Optional

from robot.senses.ears import fix_top_misheard, quick_command, strip_wake_word

log = logging.getLogger(__name__)


class Session:
    def __init__(self, cfg: Dict[str, Any], agent: Any) -> None:
        listen = dict(cfg.get("listen") or {})
        self.mode = str(listen.get("mode", "always")).lower()          # always | wake_word
        self.wake_words: List[str] = [str(w) for w in (listen.get("wake_words") or ["robot"])]
        self.agent = agent
        self.on_submit = None          # optional fn(text, source, result) - the app's conversation view
        self.q: "queue.Queue" = queue.Queue()
        self.done = threading.Event()
        self.idle = threading.Event()
        self.idle.set()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "Session":
        self._thread = threading.Thread(target=self._loop, name="brain", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self.done.set()
        self.q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5)

    # ---------------------------------------------------------------- in --
    def submit(self, text: str, source: str = "keyboard", t_heard: Optional[float] = None) -> str:
        """A sentence from the keyboard or the microphone. Returns what happened with it:
        'stop' | 'pause' | 'resume' (done at once) | 'queued' (for the brain) | 'ignored'."""
        text = (text or "").strip()
        if not text or self.done.is_set():
            return "ignored"
        t_heard = time.monotonic() if t_heard is None else t_heard
        kind = quick_command(text)
        if source == "voice" and self.mode == "wake_word" and kind != "stop":
            stripped = strip_wake_word(text, self.wake_words)
            if stripped is None:
                self.agent.log_event("ignored", {"text": text, "why": "no wake word"})
                return "ignored"
            text = stripped
            kind = quick_command(text)
        if kind == "stop" and not self._arm_moving():
            # nothing to stop: "Stop right to bin 1" was "top right to bin 1" (robot test 2 Dec)
            fixed = fix_top_misheard(text)
            if fixed != text.lower():
                self.agent.log_event("misheard", {"text": text, "as": fixed})
                text, kind = fixed, quick_command(fixed)
        if kind is not None:
            self._told(text, source, kind)
            self.agent.quick(kind, text, t_heard)
            return kind
        self._told(text, source, "queued")
        self.idle.clear()
        self.q.put((text, t_heard, self.agent.hands.stop_epoch))
        return "queued"

    def _arm_moving(self) -> bool:
        hands = self.agent.hands
        try:
            return bool(hands.busy() or getattr(hands.arm, "busy", lambda: False)())
        except Exception:  # noqa: BLE001
            return True                       # cannot tell: treat "stop" as a stop

    def _told(self, text: str, source: str, result: str) -> None:
        if self.on_submit is not None:
            try:
                self.on_submit(text, source, result)
            except Exception:  # noqa: BLE001
                log.exception("on_submit failed")

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Until every submitted sentence has been handled by the brain (tests, 'goodbye')."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.q.empty() and self.idle.is_set():
                return True
            time.sleep(0.02)
        return False

    # -------------------------------------------------------------- brain --
    def _loop(self) -> None:
        while not self.done.is_set():
            item = self.q.get()
            if item is None:
                break
            text, t_heard, epoch = item
            self.idle.clear()
            try:
                go_on = self.agent.handle(text, t_heard=t_heard, epoch=epoch)
            except Exception:  # noqa: BLE001 - the brain must never die
                log.exception("the brain failed on: %s", text)
                go_on = True
            if self.q.empty():
                self.idle.set()
            if not go_on:
                self.done.set()
        self.idle.set()
