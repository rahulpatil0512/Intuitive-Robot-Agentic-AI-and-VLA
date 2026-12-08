"""Emergency stop by key press, also while the program waits for typed input.

The key (config.yaml runtime.estop_key, default Esc) is watched by a global
keyboard listener (pynput) in its own thread. Pressing it calls runtime.estop():
the run segment ends at once and the arm HOLDS its position.

The power switch of the arm is still the real emergency stop. This key is the
fast software stop. (The spoken word "stop" comes in Phase 4.)
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)


class KeyStop:
    def __init__(self, key: str, on_stop: Callable[[str], None]) -> None:
        self.key = str(key or "esc").lower()
        self.on_stop = on_stop
        self._listener: Any = None
        self.active = False

    def start(self) -> Optional[str]:
        """Start watching the key. Returns None, or the reason why it is not available."""
        try:
            from pynput import keyboard
        except Exception as exc:  # noqa: BLE001
            return f"pynput not available ({exc})"
        wanted = getattr(keyboard.Key, self.key, None)

        def on_press(k: Any) -> None:
            hit = (k == wanted) if wanted is not None else (getattr(k, "char", None) == self.key)
            if hit:
                try:
                    self.on_stop(f"key {self.key}")
                except Exception:  # noqa: BLE001
                    log.exception("emergency stop callback failed")

        try:
            self._listener = keyboard.Listener(on_press=on_press)
            self._listener.daemon = True
            self._listener.start()
            self.active = True
            return None
        except Exception as exc:  # noqa: BLE001
            return f"key listener failed ({exc})"

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self.active = False


class KeyHold:
    """A key held down anywhere (global, pynput): on_down() once when it goes down, on_up() when it
    is let go. Push-to-talk (listen.ptt_key, default right Ctrl). Key repeats are ignored."""

    def __init__(self, key: str, on_down: Callable[[], None], on_up: Callable[[], None]) -> None:
        self.key = str(key or "ctrl_r").lower()
        self.on_down, self.on_up = on_down, on_up
        self._listener: Any = None
        self.down = False
        self.active = False

    def start(self) -> Optional[str]:
        try:
            from pynput import keyboard
        except Exception as exc:  # noqa: BLE001
            return f"pynput not available ({exc})"
        wanted = getattr(keyboard.Key, self.key, None)

        def hit(k: Any) -> bool:
            return (k == wanted) if wanted is not None else (getattr(k, "char", None) == self.key)

        def on_press(k: Any) -> None:
            if hit(k) and not self.down:
                self.down = True
                try:
                    self.on_down()
                except Exception:  # noqa: BLE001
                    log.exception("key down callback failed")

        def on_release(k: Any) -> None:
            if hit(k) and self.down:
                self.down = False
                try:
                    self.on_up()
                except Exception:  # noqa: BLE001
                    log.exception("key up callback failed")

        try:
            self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            self._listener.daemon = True
            self._listener.start()
            self.active = True
            return None
        except Exception as exc:  # noqa: BLE001
            return f"key listener failed ({exc})"

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self.active = False
