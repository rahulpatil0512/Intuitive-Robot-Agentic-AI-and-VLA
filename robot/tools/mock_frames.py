"""Camera pictures for the mock robot (desk tests without the arm).

    python main.py make-mock-frames --episode 0 --seconds 10

Reads `seconds` of both cameras from one recorded episode (read-only) and saves
them as data/mock_frames.npz (RGB, uint8). The mock robot plays them in a loop,
so the policy sees real pictures of your table. The file is not committed
(lab pictures, see .gitignore).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def make(cfg: Dict[str, Any], episode: int = 0, seconds: float = 10.0, out: str = "") -> Path:
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from robot.config import resolve
    from robot.tools.lerobot_cli import LeRobot
    lr = LeRobot(cfg)
    ds = LeRobotDataset(lr.repo_id, root=lr.root)
    start = int(ds.meta.episodes[episode]["dataset_from_index"])
    end = int(ds.meta.episodes[episode]["dataset_to_index"])
    n = min(end - start, int(seconds * ds.meta.fps))
    keys = [k for k in ds.meta.features if k.startswith("observation.images.")]
    frames: Dict[str, list] = {k.split(".")[-1]: [] for k in keys}
    for i in range(start, start + n):
        item = ds[i]
        for k in keys:
            img = item[k]                                   # C x H x W, float 0..1
            frames[k.split(".")[-1]].append((img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    path = resolve(out or str((cfg.get("runtime") or {}).get("mock_frames") or "data/mock_frames.npz"))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.stack(v) for k, v in frames.items()})
    return path
