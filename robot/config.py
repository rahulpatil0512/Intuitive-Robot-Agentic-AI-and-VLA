"""Load config.yaml and resolve paths relative to the project folder."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    for section in ("scene", "robot", "teleop", "cameras", "lerobot", "dataset", "training",
                    "vla", "agent", "llm", "vlm", "perception", "stt", "audio", "tts"):
        if section not in cfg:
            raise ValueError(f"config.yaml is missing the '{section}' section")
    return cfg


def resolve(path_str: str) -> Path:
    """Relative paths in the config are relative to the project folder."""
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p
