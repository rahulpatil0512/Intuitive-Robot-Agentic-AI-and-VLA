"""Pause when a hand is in the arm's way (8 Dec).

The live eyes look for a hand in every overhead picture (robot/senses/hands_watch.py). When a hand
is over the holder for a moment (debounce `on_s`), the arm is told to HOLD: a move that is still at
rest, reaching for or grasping its pill stays where it is (robot/body/runtime.py VLARuntime.hold).
When the hand has been gone for `off_s`, the arm goes on by itself. A move that already carries
its pill away is not held (moving on takes the arm away from the hand).

The robot says why it waits (only when the arm was really working) and when it goes on. If
something stays in the holder zone for `nag_s`, it says so once; "continue" (or the Continue button)
overrides the guard for `override_s` - for a skin-coloured thing that is not a hand.
Nothing here moves the arm.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

log = logging.getLogger(__name__)

DEFAULTS = {"hand_pause": True, "on_s": 0.3, "off_s": 1.0, "nag_s": 15.0, "override_s": 20.0}


class HandGuard:
    def __init__(self, cfg: Dict[str, Any], arm: Any, say: Callable[[str], None],
                 busy: Callable[[], bool], log_event: Optional[Callable[[str, Dict[str, Any]], None]] = None
                 ) -> None:
        c = {**DEFAULTS, **(cfg.get("safety") or {})}
        self.enabled = bool(c["hand_pause"]) and hasattr(arm, "hold")
        self.on_s, self.off_s = float(c["on_s"]), float(c["off_s"])
        self.nag_s, self.override_s = float(c["nag_s"]), float(c["override_s"])
        self.arm, self.say, self.busy, self.log_event = arm, say, busy, log_event
        self.holding = False
        self.first_in: Optional[float] = None
        self.last_in = -1e9
        self.since = 0.0
        self.spoke = False
        self.nagged = False
        self.override_until = -1e9
        self._lock = threading.Lock()

    def _log(self, kind: str, **data: Any) -> None:
        if self.log_event is not None:
            try:
                self.log_event(kind, data)
            except Exception:  # noqa: BLE001
                log.exception("log failed")

    def _say(self, text: str) -> None:
        try:
            self.say(text)
        except Exception:  # noqa: BLE001
            log.exception("speaking failed")

    def on_hand(self, hand: Any, now: Optional[float] = None) -> None:
        """Called after every overhead picture with the hand seen (or None)."""
        if not self.enabled:
            return
        now = time.monotonic() if now is None else now
        in_way = hand is not None and bool(getattr(hand, "in_holder", False))
        say = ""
        with self._lock:
            if in_way:
                self.last_in = now
                if self.first_in is None:
                    self.first_in = now
            else:
                self.first_in = None
            if (not self.holding and in_way and now - self.first_in >= self.on_s
                    and now >= self.override_until):
                self.holding, self.since, self.spoke, self.nagged = True, now, False, False
                self.arm.hold(True, "hand in the way")
                self._log("hand_hold", on=True)
            if self.holding and not in_way and now - self.last_in >= self.off_s:
                self.holding = False
                self.arm.hold(False)
                self._log("hand_hold", on=False, seconds=round(now - self.since, 1))
                if self.spoke:
                    say = "Thanks. I go on."
            elif self.holding:
                working = bool(self.busy())
                if working and not self.spoke:
                    self.spoke = True
                    say = "I'll wait. Your hand is in my way."
                elif working and not self.nagged and now - self.since > self.nag_s:
                    self.nagged = True
                    say = "Something is still in my way at the holder. Say continue when it is safe."
        if say:
            self._say(say)

    def override(self) -> bool:
        """'continue' while held: go on now, and ignore the holder zone for override_s.
        Returns True if a hold was released."""
        with self._lock:
            self.override_until = time.monotonic() + self.override_s
            was = self.holding
            if was:
                self.holding = False
                self.arm.hold(False)
                self._log("hand_hold", on=False, override=True)
        return was
