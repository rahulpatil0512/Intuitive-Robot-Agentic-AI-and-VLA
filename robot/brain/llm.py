"""Small client for a local Ollama server (text model and vision model).

Everything runs on your own PC. No API key, no cost.
Every method returns None on failure, so the robot keeps working without it.

keep_alive = -1 on every request: a model, once loaded, stays in its GPU for the whole
session (Phase 4: nothing is unloaded or reloaded after the greeting).
"""
from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger(__name__)


class Ollama:
    def __init__(self, cfg: Dict[str, Any], base_url: Optional[str] = None) -> None:
        self.enabled = bool(cfg.get("enabled", True))
        self.base_url = str(base_url or cfg.get("base_url", "http://localhost:11434")).rstrip("/")
        self.model = str(cfg.get("model", ""))
        self.timeout = float(cfg.get("timeout_s", 40))
        self.keep_alive = cfg.get("keep_alive", -1)
        # context window in tokens (None = the server's default, 4096 in Ollama). The reasoner's
        # world model + conversation stays well below 4096; set llm.num_ctx if you add more.
        self.num_ctx = cfg.get("num_ctx")
        # models with a thinking mode (qwen3): false = no hidden <think> text - the reasoner asks
        # for its own short "think" field instead (faster). None = do not send the option.
        self.think = cfg.get("think")
        self.last_timing: Dict[str, float] = {}

    def status(self) -> str:
        """'ok', or a readable reason why the model cannot be used."""
        if not self.enabled:
            return "disabled in config"
        try:
            import requests
            r = requests.get(f"{self.base_url}/api/tags", timeout=4)
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
        except Exception as exc:  # noqa: BLE001
            return f"not reachable at {self.base_url} ({type(exc).__name__})"
        wanted = self.model if ":" in self.model else self.model + ":latest"
        if wanted not in names and self.model not in names:
            return f"running, but model '{self.model}' is not pulled (ollama pull {self.model})"
        return "ok"

    def _body(self, system: str, user: str, images: Optional[List[bytes]], stream: bool,
              history: Optional[List[Dict[str, str]]] = None,
              schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        message: Dict[str, Any] = {"role": "user", "content": user}
        if images:
            message["images"] = [base64.b64encode(b).decode("ascii") for b in images]
        options: Dict[str, Any] = {"temperature": 0}
        if self.num_ctx:
            options["num_ctx"] = int(self.num_ctx)
        # schema: Ollama's structured output - the model can only write JSON of that shape
        body = {"model": self.model, "stream": stream, "format": schema or "json", "keep_alive": self.keep_alive,
                "options": options,
                "messages": [{"role": "system", "content": system}, *(history or []), message]}
        if self.think is not None:
            body["think"] = bool(self.think)
        return body

    def chat_json(self, system: str, user: str,
                  images: Optional[List[bytes]] = None,
                  history: Optional[List[Dict[str, str]]] = None,
                  schema: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Ask for a JSON answer. `images` are PNG/JPG bytes for a vision model."""
        if not self.enabled:
            return None
        t0 = time.monotonic()
        try:
            import requests
            r = requests.post(f"{self.base_url}/api/chat", timeout=self.timeout,
                              json=self._body(system, user, images, False, history, schema))
            r.raise_for_status()
            data = json.loads(r.json()["message"]["content"])
            self.last_timing = {"total_s": round(time.monotonic() - t0, 3)}
            return data if isinstance(data, dict) else None
        except Exception as exc:  # noqa: BLE001
            log.warning("Ollama model %s gave no usable answer (%s).", self.model, exc)
            return None

    def chat_stream(self, system: str, user: str, on_text: Callable[[str], None],
                    history: Optional[List[Dict[str, str]]] = None,
                    schema: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Like chat_json, but the answer arrives piece by piece: on_text(piece) for every piece,
        so the robot can start speaking while the rest is still being written."""
        if not self.enabled:
            return None
        t0 = time.monotonic()
        first = None
        parts: List[str] = []
        try:
            import requests
            with requests.post(f"{self.base_url}/api/chat", timeout=self.timeout, stream=True,
                               json=self._body(system, user, None, True, history, schema)) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    msg = json.loads(line)
                    piece = (msg.get("message") or {}).get("content", "")
                    if piece:
                        if first is None:
                            first = time.monotonic() - t0
                        parts.append(piece)
                        try:
                            on_text(piece)
                        except Exception:  # noqa: BLE001 - a speaking problem must not lose the answer
                            log.exception("on_text failed")
                    if msg.get("done"):
                        break
            data = json.loads("".join(parts))
            self.last_timing = {"first_token_s": round(first or 0.0, 3),
                                "total_s": round(time.monotonic() - t0, 3)}
            return data if isinstance(data, dict) else None
        except Exception as exc:  # noqa: BLE001
            log.warning("Ollama model %s gave no usable streamed answer (%s).", self.model, exc)
            return None

    def warm(self, system: str = "Reply {}", user: str = "Reply {}") -> float:
        """Load the model into its GPU now (and keep it there). Returns the seconds it took."""
        t0 = time.monotonic()
        timeout, self.timeout = self.timeout, max(self.timeout, 180.0)   # the first load from disk can take > 40 s
        try:
            self.chat_json(system, user)
        finally:
            self.timeout = timeout
        return round(time.monotonic() - t0, 2)

    def unload(self) -> None:
        """Free the GPU memory this model uses (it reloads by itself when needed)."""
        if not self.enabled:
            return
        try:
            import requests
            requests.post(f"{self.base_url}/api/generate", timeout=10,
                          json={"model": self.model, "keep_alive": 0})
        except Exception:  # noqa: BLE001
            pass
