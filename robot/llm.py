"""Small client for a local Ollama server (text model and vision model).

Everything runs on your own PC. No API key, no cost.
Every method returns None on failure, so the robot keeps working without it.
"""
from __future__ import annotations

import base64
import json
import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


class Ollama:
    def __init__(self, cfg: Dict[str, Any], base_url: Optional[str] = None) -> None:
        self.enabled = bool(cfg.get("enabled", True))
        self.base_url = str(base_url or cfg.get("base_url", "http://localhost:11434")).rstrip("/")
        self.model = str(cfg.get("model", ""))
        self.timeout = float(cfg.get("timeout_s", 40))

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

    def chat_json(self, system: str, user: str,
                  images: Optional[List[bytes]] = None) -> Optional[Dict[str, Any]]:
        """Ask for a JSON answer. `images` are PNG/JPG bytes for a vision model."""
        if not self.enabled:
            return None
        message: Dict[str, Any] = {"role": "user", "content": user}
        if images:
            message["images"] = [base64.b64encode(b).decode("ascii") for b in images]
        try:
            import requests
            r = requests.post(f"{self.base_url}/api/chat", timeout=self.timeout, json={
                "model": self.model, "stream": False, "format": "json",
                "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system}, message]})
            r.raise_for_status()
            data = json.loads(r.json()["message"]["content"])
            return data if isinstance(data, dict) else None
        except Exception as exc:  # noqa: BLE001
            log.warning("Ollama model %s gave no usable answer (%s).", self.model, exc)
            return None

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
