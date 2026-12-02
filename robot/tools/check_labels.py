"""Check that every episode's target fits its movement. (No robot, a few seconds.)

    python main.py check-labels

Used after make-target-dataset filled in targets from the recording order.
Each episode's arm movement is compared with the AVERAGE movement of every
target (its own episode left out). If an episode moves most like a different
target than it is labelled with, it is listed as suspicious - for example
because one recording command saved 5 or 7 episodes instead of 6.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

STATE, ACTION = "observation.state", "action"


def nearest_target_check(features: Dict[int, np.ndarray], labels: Dict[int, int]) -> List[Dict[str, Any]]:
    """Leave-one-out nearest average. Returns one row per episode."""
    rows = []
    groups = sorted(set(labels.values()))
    for ep, feat in features.items():
        dist = {}
        for g in groups:
            members = [features[e] for e, l in labels.items() if l == g and e != ep]
            if members:
                dist[g] = float(np.linalg.norm(feat - np.mean(members, axis=0)))
        best = min(dist, key=dist.get)
        own = dist.get(labels[ep], float("inf"))
        rows.append({"episode": ep, "label": labels[ep], "nearest": best, "ok": best == labels[ep],
                     "margin": (sorted(dist.values())[1] - dist[best]) if len(dist) > 1 else 0.0,
                     "own_dist": own, "best_dist": dist[best]})
    return sorted(rows, key=lambda r: r["episode"])


def episode_features(root: Path, n_points: int = 40, n_joints: int = 5):
    """Arm movement of each episode (first 5 joints, no gripper), resampled to n_points."""
    import pandas as pd
    files = sorted((Path(root) / "data").glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", ACTION, STATE])
                    for f in files], ignore_index=True).sort_values(["episode_index", "frame_index"])
    feats, targets = {}, {}
    for ep, g in df.groupby("episode_index"):
        act = np.stack(g[ACTION].to_numpy())[:, :n_joints].astype(np.float64)
        idx = np.linspace(0, len(act) - 1, n_points).round().astype(int)
        feats[int(ep)] = act[idx].ravel()
        targets[int(ep)] = np.stack(g[STATE].to_numpy())[0, 6:]
    # Joints keep their own units (all about -100..100), so a joint that barely
    # moves (e.g. wrist roll) cannot drown out the joints that carry the target.
    return feats, targets


def main_from_config(cfg: Dict[str, Any]) -> int:
    from robot.tools.lerobot_cli import LeRobot
    holes, n_bins = list(cfg["scene"]["holes"]), int(cfg["scene"]["bins"])
    root = LeRobot(cfg).root
    if not (root / "meta" / "info.json").exists():
        print(f"[ERROR] No dataset at {root}. Run make-target-dataset first.")
        return 1
    feats, targets = episode_features(root)
    if not targets or len(next(iter(targets.values()))) != len(holes) + n_bins:
        print("[ERROR] This dataset has no target numbers.")
        return 1
    pairs = [(h, b) for h in holes for b in range(1, n_bins + 1)]
    labels = {}
    for ep, t in targets.items():
        labels[ep] = pairs.index((holes[int(np.argmax(t[:len(holes)]))], int(np.argmax(t[len(holes):])) + 1))
    rows = nearest_target_check(feats, labels)
    bad = [r for r in rows if not r["ok"]]
    name = lambda i: f"{pairs[i][0]} -> bin {pairs[i][1]}"  # noqa: E731
    print(f"Dataset: {root}\n")
    for r in rows:
        print(f"  episode {r['episode']:>2}  label: {name(r['label']):<24} moves like: "
              f"{name(r['nearest']):<24} {'ok' if r['ok'] else 'SUSPICIOUS'}")
    print(f"\n  {len(rows) - len(bad)} of {len(rows)} episodes move like their label.")
    if not bad:
        print("  -> Labels are consistent. Start training (python main.py train).")
    else:
        print(f"  -> Suspicious: {[r['episode'] for r in bad]}. Replay each one on the robot "
              "(lerobot-replay ... --dataset.episode=N) and tell me where the arm really goes.")
    return 0
