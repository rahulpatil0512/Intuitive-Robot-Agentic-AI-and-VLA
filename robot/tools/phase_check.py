"""Offline check of the phase tracker on the recorded episodes. (No robot, a few seconds.)

    python main.py phase-check

Runs robot/body/arm_phases.py over every recorded episode exactly as it would run on
the robot (one sample per frame) and prints, per episode, when the arm left
rest, grasped, released and was back. Every episode should reach DONE and hold
a pill. This is also how the thresholds in config.yaml (vla.phases) were chosen.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from robot.body.arm_phases import PhaseConfig, PhaseTracker

STATE = "observation.state"


def track_episodes(root: Path, cfg: PhaseConfig) -> List[Dict[str, Any]]:
    import json

    import numpy as np
    import pandas as pd
    info = json.loads((Path(root) / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(info["fps"])
    files = sorted((Path(root) / "data").glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", STATE]) for f in files])
    df = df.sort_values(["episode_index", "frame_index"])
    rows = []
    for ep, g in df.groupby("episode_index"):
        s = np.stack(g[STATE].to_numpy())
        tr = PhaseTracker(cfg)
        for i, row in enumerate(s):
            tr.update(row[:5].tolist(), float(row[5]), now=i / fps)
        ev = {e.phase: e.t for e in tr.events}
        rows.append({"episode": int(ep), "seconds": round(len(s) / fps, 1), "final": tr.phase,
                     "leave": ev.get("REACH"), "grasp": ev.get("GRASP"), "release": ev.get("RELEASE"),
                     "done": ev.get("DONE"), "pill_held": tr.pill_held(),
                     "idle_after_done": round(len(s) / fps - ev["DONE"], 1) if "DONE" in ev else None})
    return rows


def main_from_config(cfg: Dict[str, Any]) -> int:
    from robot.tools.lerobot_cli import LeRobot
    root = LeRobot(cfg).root
    if not (root / "meta" / "info.json").exists():
        print(f"[ERROR] No dataset at {root}")
        return 1
    pcfg = PhaseConfig.from_dict(cfg["vla"].get("phases"))
    rows = track_episodes(root, pcfg)
    print(f"Dataset: {root}\n")
    print(f"  {'ep':>3} {'length':>7} {'left rest':>9} {'grasp':>6} {'release':>8} {'done':>6} "
          f"{'pill':>5}  result")
    for r in rows:
        f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
        ok = r["final"] == "DONE" and r["pill_held"]
        print(f"  {r['episode']:>3} {r['seconds']:>6.1f}s {f(r['leave']):>9} {f(r['grasp']):>6} "
              f"{f(r['release']):>8} {f(r['done']):>6} {str(r['pill_held']):>5}  "
              f"{'ok' if ok else 'CHECK (' + r['final'] + ')'}")
    good = sum(r["final"] == "DONE" and bool(r["pill_held"]) for r in rows)
    import statistics as st
    leave = [r["leave"] for r in rows if r["leave"] is not None]
    print(f"\n  {good} of {len(rows)} episodes: all phases found and a pill in the gripper.")
    if leave:
        print(f"  The arm left rest after {st.median(leave):.1f} s (median) of standing still "
              f"(min {min(leave):.1f}, max {max(leave):.1f}).")
    return 0
