"""Every trained arm model on this PC, for the app's model picker and `python main.py models`.

LeRobot has many policy types. The runtime (robot/body/runtime.py) loads any of them the same
way (PreTrainedConfig + RolloutConfig); only the inference differs:
  * RTC (real-time chunking: the next chunk is computed while the arm moves) for flow-matching
    VLAs that support it: smolVLA, pi0, pi0.5, GR00T, ...
  * sync for the others (ACT, Diffusion Policy, VQ-BeT, ...): one chunk, then the next.

A model can drive THIS arm only if it was trained on a dataset WITH the target numbers
(robot/body/target.py, dataset name ending in "_target..."): the robot plugin always sends them.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from robot.config import PROJECT_ROOT, resolve

# policy types whose model class has supports_rtc() (LeRobot 0.7, lerobot/policies/*/modeling_*.py)
RTC_TYPES = {"smolvla", "pi0", "pi05", "groot", "evo1", "molmoact2", "lingbot_vla_v2"}
NAMES = {"smolvla": "smolVLA", "act": "ACT", "diffusion": "Diffusion Policy", "pi0": "pi0", "pi05": "pi0.5",
         "pi0_fast": "pi0-FAST", "xvla": "X-VLA", "groot": "GR00T N1.7", "vqbet": "VQ-BeT", "tdmpc": "TD-MPC",
         "wall_x": "WALL-OSS", "multi_task_dit": "Multi-task DiT", "evo1": "EVO-1", "vla_jepa": "VLA-JEPA"}
# policies that read the sentence (vision-language-action); the others only see cameras + state
LANGUAGE = {"smolvla", "pi0", "pi05", "pi0_fast", "xvla", "groot", "wall_x", "evo1", "molmoact2",
            "lingbot_vla_v2", "multi_task_dit", "vla_jepa"}


@dataclass
class ModelInfo:
    path: str                  # the pretrained_model folder, relative to the project when inside it
    run: str                   # training run folder name, e.g. smolvla_intuitive_pills_48_target_trim2
    step: str                  # checkpoint, e.g. "020000"
    type: str                  # LeRobot policy type, e.g. "smolvla"
    name: str                  # "smolVLA"
    language: bool             # reads the sentence
    inference: str             # "rtc" | "sync"
    dataset: str
    target: bool               # trained with the target numbers -> can drive this arm
    trimmed: bool              # trained on the trimmed recordings (starts at once)
    size_mb: float
    usable: bool
    why_not: str = ""
    label: str = ""
    default: bool = False

    def brief(self) -> Dict[str, Any]:
        return asdict(self)


def target_mode(path: Any) -> str:
    """'point' when the model was trained with POINT targets (where the pill is; dataset name with
    "_point", or target_x in the training data's state names), else 'hole'."""
    p = resolve(str(path))
    tc = p / "train_config.json"
    try:
        ds = (json.loads(tc.read_text(encoding="utf-8")).get("dataset") or {}) if tc.is_file() else {}
    except (OSError, ValueError):
        ds = {}
    if "_point" in str(ds.get("repo_id") or ""):
        return "point"
    root = ds.get("root")
    if root:
        info = Path(str(root)) / "meta" / "info.json"
        try:
            names = json.loads(info.read_text(encoding="utf-8"))["features"]["observation.state"]["names"]
            if "target_x.pos" in names:
                return "point"
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return "hole"


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def model_info(path: Any) -> Optional[ModelInfo]:
    """Read one pretrained_model folder (config.json, train_config.json)."""
    p = resolve(str(path))
    cfg_file = p / "config.json"
    if not cfg_file.is_file():
        return None
    try:
        conf = json.loads(cfg_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ptype = str(conf.get("type") or "?")
    dataset = ""
    tc = p / "train_config.json"
    if tc.is_file():
        try:
            dataset = str((json.loads(tc.read_text(encoding="utf-8")).get("dataset") or {}).get("repo_id") or "")
        except (OSError, ValueError):
            pass
    dataset = dataset.split("/")[-1]
    size = sum(f.stat().st_size for f in p.glob("*.safetensors")) / 2 ** 20
    step = p.parent.name if p.name == "pretrained_model" else ""
    run = p.parent.parent.parent.name if p.name == "pretrained_model" else p.name
    target = "_target" in dataset or "_point" in dataset
    trimmed = "trim" in dataset
    usable, why = True, ""
    if not target:
        usable, why = False, "trained without the target numbers (v1 data): it cannot be told which hole"
    if not list(p.glob("*.safetensors")):
        usable, why = False, "no weights in this folder"
    name = NAMES.get(ptype, ptype)
    label = f"{name} - {run.replace(ptype + '_', '', 1)} - step {int(step) if step.isdigit() else step}"
    return ModelInfo(path=_rel(p), run=run, step=step, type=ptype, name=name, language=ptype in LANGUAGE,
                     inference="rtc" if ptype in RTC_TYPES else "sync", dataset=dataset, target=target,
                     trimmed=trimmed, size_mb=round(size, 1), usable=usable, why_not=why, label=label)


def listed_models(entries: List[Any]) -> Dict[str, ModelInfo]:
    """vla.models in config.yaml (17 Dec): the app offers exactly these, in this order - one checkpoint
    per trained model. An entry is a path, or {path: ..., label: ...}."""
    found: Dict[str, ModelInfo] = {}
    for entry in entries:
        path, label = (entry, "") if isinstance(entry, str) else (str(entry.get("path") or ""), str(entry.get("label") or ""))
        info = model_info(path)
        if info is None:
            p = resolve(path)
            info = ModelInfo(path=_rel(p), run=p.name, step="", type="?", name=label.split(" - ")[0] or p.name,
                             language=False, inference="sync", dataset="", target=False, trimmed=False,
                             size_mb=0.0, usable=False, why_not="not found on this PC: " + str(p))
        if label:
            info.label = label
        found[info.path] = info
    return found


def list_models(cfg: Dict[str, Any]) -> List[ModelInfo]:
    """vla.models from config.yaml when set (the curated list), else every checkpoint under
    training.output_dir (newest training first); plus vla.policy_path, marked as the default."""
    from robot.tools.lerobot_cli import LeRobot
    out = resolve(str(cfg["training"].get("output_dir", "outputs/train")))
    entries = (cfg.get("vla") or {}).get("models") or []
    found: Dict[str, ModelInfo] = listed_models(entries) if entries else {}
    runs = sorted((d for d in out.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True) \
        if out.is_dir() and not entries else []
    for run in runs:
        ckpts = run / "checkpoints"
        if not ckpts.is_dir():
            continue
        for step in sorted((d for d in ckpts.iterdir() if d.name.isdigit()), key=lambda d: d.name, reverse=True):
            info = model_info(step / "pretrained_model")
            if info is not None:
                found[info.path] = info
    default = LeRobot(cfg).find_policy()
    if default is not None:
        info = found.get(_rel(Path(default))) or model_info(default)
        if info is not None:
            info.default = True
            found[info.path] = info
    return list(found.values())


def find_model(cfg: Dict[str, Any], path: str) -> Optional[ModelInfo]:
    key = _rel(resolve(path))
    return next((m for m in list_models(cfg) if m.path == key), None) or model_info(path)


def session_settings(cfg: Dict[str, Any], info: Optional[ModelInfo]) -> List[str]:
    """Adjust this session's settings to the chosen model (config.yaml stays unchanged).
    Returns what was changed, for the log."""
    if info is None:
        return []
    notes = []
    rc = cfg.setdefault("runtime", {})
    if not info.trimmed and float(rc.get("stall_leave_s", 20)) < 20:
        # trained on the untrimmed recordings: it waits up to ~18 s at rest before it moves
        rc["stall_leave_s"] = 20
        notes.append("stall_leave_s 20 (this model waits at rest before it moves)")
    return notes
