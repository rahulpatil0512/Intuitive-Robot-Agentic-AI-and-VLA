"""Phase 5: how long the arm stands still in the recordings, and a TRIMMED copy without that wait.

    python main.py trim-dataset --analyse     only measure (seconds, no files written)
    python main.py trim-dataset               measure + write the trimmed copy (about 10-20 minutes)

Why: the 48 episodes start with about 8 s of standing still (median, measured 26 Nov). The model
copies that: on the robot it waits (and jitters) 2 to 18 s before it moves. The trimmed copy keeps
only `keep_s` (0.5 s) of rest before the first motion and after the last one.

"Moving" = any of the 6 joints (gripper included) is more than `threshold` (1.0, in the dataset's
joint units) away from where it was in the first frame (start) / the last frame (end), on the leader
arm (the action) or the follower (the state); see motion_bounds() for the follower's start snap. At rest the
recorded joints are completely still (speed 0 apart from single encoder steps), so the measure does
not depend much on the threshold (1.0 and 2.0 give the same seconds within 0.15 s).

The ORIGINAL dataset is only read, never changed. The copy is written to the project's
datasets\\ folder (git-ignored), first as <name>_tmp, renamed when complete.
Videos are decoded and encoded again by LeRobot (its own writer), so the copy is a normal
LeRobot dataset that lerobot-train reads like the original.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

STATE, ACTION = "observation.state", "action"
DEFAULT_KEYS = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def _frames(root: Path):
    import pandas as pd
    files = sorted((Path(root) / "data").glob("*/*.parquet"))
    cols = ["episode_index", "frame_index", "task_index", STATE, ACTION]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def _first(moving) -> Optional[int]:
    import numpy as np
    return int(np.argmax(moving)) if moving.any() else None


def motion_bounds(state, action, threshold: float = 1.0, settle: int = 15):
    """(first, last, first_by) moving frame of one episode, or None if nothing moves.

    START: your hand on the leader arm (the action) is the real motion. The follower (the state)
    moves 0.1 to 0.23 s after it. But in episodes 0 and 30 the follower SNAPS 4 to 9 units in the
    first 0.1 s (it jumps to where the leader is) and then stands still ~6.5 s; measured against
    frame 0 that snap looked like "motion" and nothing was trimmed (found 27 Nov). So the follower
    counts only against where it is after `settle` frames (0.5 s); whichever arm moves first wins.
    END: whichever arm stops last (the follower lags behind the leader).
    """
    import numpy as np
    s, a = np.asarray(state, dtype=float), np.asarray(action, dtype=float)
    n = len(s)
    k = min(settle, n - 1)
    fa = _first(np.abs(a - a[0]).max(axis=1) > threshold)
    fs = _first(np.abs(s[k:] - s[k]).max(axis=1) > threshold)
    fs = None if fs is None else fs + k
    if fa is None and fs is None:
        return None
    if fs is None or (fa is not None and fa <= fs):
        first, by = fa, "leader"
    else:
        first, by = fs, "follower"
    la = _first((np.abs(a - a[-1]).max(axis=1) > threshold)[::-1])
    ls = _first((np.abs(s - s[-1]).max(axis=1) > threshold)[::-1])
    last = max(n - 1 - x for x in (la, ls) if x is not None)
    if last < first:
        return None
    return first, last, by


def idle_table(root: Path, threshold: float = 1.0, keep_s: float = 0.5, joints: int = 6) -> List[Dict[str, Any]]:
    """Per episode: frames, first/last moving frame, idle seconds, and the frames a trim keeps."""
    import numpy as np
    info = json.loads((Path(root) / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(info["fps"])
    keep = int(round(keep_s * fps))
    rows = []
    for ep, g in _frames(root).groupby("episode_index"):
        s = np.stack(g[STATE].to_numpy())[:, :joints]
        act = np.stack(g[ACTION].to_numpy())[:, :joints]
        n = len(s)
        b = motion_bounds(s, act, threshold, settle=keep)
        if b is None:
            rows.append({"episode": int(ep), "frames": n, "seconds": round(n / fps, 2), "moves": False})
            continue
        first, last, by = b
        a, b = max(0, first - keep), min(n - 1, last + keep)
        rows.append({"episode": int(ep), "frames": n, "seconds": round(n / fps, 2), "moves": True,
                     "first_motion": first, "last_motion": last, "first_motion_by": by,
                     "idle_start_s": round(first / fps, 2), "idle_end_s": round((n - 1 - last) / fps, 2),
                     "active_s": round((last - first + 1) / fps, 2),
                     "keep_from": a, "keep_to": b, "kept_s": round((b - a + 1) / fps, 2)})
    return rows


def summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    import numpy as np
    m = [r for r in rows if r.get("moves")]

    def stats(key: str) -> Dict[str, float]:
        v = np.array([r[key] for r in m], dtype=float)
        return {"median": round(float(np.median(v)), 2), "min": round(float(v.min()), 2),
                "max": round(float(v.max()), 2), "mean": round(float(v.mean()), 2)} if len(v) else {}
    return {"episodes": len(rows), "without_motion": len(rows) - len(m),
            "length_s": stats("seconds"), "idle_start_s": stats("idle_start_s"), "idle_end_s": stats("idle_end_s"),
            "active_s": stats("active_s"), "kept_s": stats("kept_s"),
            "frames_before": int(sum(r["frames"] for r in rows)),
            "frames_after": int(sum(r["keep_to"] - r["keep_from"] + 1 for r in m))}


def print_table(rows: List[Dict[str, Any]], s: Dict[str, Any]) -> None:
    print(f"  {'ep':>3} {'length':>7} {'idle start':>10} {'idle end':>9} {'moving':>7} {'kept':>6}")
    for r in rows:
        if not r.get("moves"):
            print(f"  {r['episode']:>3} {r['seconds']:>6.1f}s   NO MOTION FOUND - left out")
            continue
        print(f"  {r['episode']:>3} {r['seconds']:>6.1f}s {r['idle_start_s']:>9.1f}s {r['idle_end_s']:>8.1f}s "
              f"{r['active_s']:>6.1f}s {r['kept_s']:>5.1f}s")
    f = lambda d: f"median {d['median']} s (from {d['min']} to {d['max']})"  # noqa: E731
    print(f"\n  episode length : {f(s['length_s'])}")
    print(f"  idle at start  : {f(s['idle_start_s'])}")
    print(f"  idle at end    : {f(s['idle_end_s'])}")
    print(f"  really moving  : {f(s['active_s'])}   <- the speed of your demonstrations")
    print(f"  frames         : {s['frames_before']} -> {s['frames_after']} "
          f"({100 * (1 - s['frames_after'] / max(1, s['frames_before'])):.0f} % less)")


def trim(src_root: Path, dst_root: Path, src_repo: str, dst_repo: str, rows: List[Dict[str, Any]],
         chunk: int = 120) -> Dict[str, Any]:
    """Write the trimmed copy. Returns what was written."""
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.video_utils import decode_video_frames

    src_root, dst_root = Path(src_root), Path(dst_root)
    if dst_root.exists():
        raise FileExistsError(f"{dst_root} already exists. Rename or remove it yourself first.")
    tmp = dst_root.with_name(dst_root.name + "_tmp")
    if tmp.exists():                           # a half-written copy of an earlier try: never deleted here
        raise FileExistsError(f"{tmp} exists (an unfinished earlier copy). Remove it yourself, then run again.")
    src = LeRobotDataset(src_repo, root=src_root, video_backend="pyav")
    features = {k: v for k, v in src.meta.features.items() if k not in DEFAULT_KEYS}
    video_keys = list(src.meta.video_keys)
    tasks = {int(row["task_index"]): str(text) for text, row in src.meta.tasks.iterrows()}
    fps = int(src.meta.fps)
    df = _frames(src_root)
    dst = LeRobotDataset.create(dst_repo, fps, features, root=tmp, robot_type=src.meta.robot_type,
                                use_videos=True, image_writer_threads=8)
    t0 = time.monotonic()
    written = []
    try:
        for n, r in enumerate([r for r in rows if r.get("moves")], 1):
            ep = r["episode"]
            g = df[df["episode_index"] == ep].set_index("frame_index")
            text = tasks[int(g["task_index"].iloc[0])]
            meta = src.meta.episodes[ep]
            idx = list(range(r["keep_from"], r["keep_to"] + 1))
            for c0 in range(0, len(idx), chunk):
                part = idx[c0:c0 + chunk]
                imgs = {}
                for key in video_keys:
                    path = src_root / src.meta.get_video_file_path(ep, key)
                    ts = [float(meta[f"videos/{key}/from_timestamp"]) + f / fps for f in part]
                    frames = decode_video_frames(path, ts, src.tolerance_s, "pyav", return_uint8=True)
                    imgs[key] = frames.permute(0, 2, 3, 1).numpy()          # T,C,H,W -> T,H,W,C
                for i, f in enumerate(part):
                    frame = {STATE: np.asarray(g.at[f, STATE], dtype=np.float32),
                             ACTION: np.asarray(g.at[f, ACTION], dtype=np.float32), "task": text}
                    for key in video_keys:
                        frame[key] = imgs[key][i]
                    dst.add_frame(frame)
            dst.save_episode()
            written.append({"source_episode": ep, "frames": len(idx)})
            el = time.monotonic() - t0
            print(f"  episode {ep:>2}: {len(idx)} frames kept ({n} done, {el / 60:.1f} min)", flush=True)
    finally:
        dst.finalize()
    tmp.rename(dst_root)
    return {"episodes": len(written), "frames": sum(w["frames"] for w in written), "map": written,
            "minutes": round((time.monotonic() - t0) / 60, 1)}


def verify(src_root: Path, dst_root: Path, src_repo: str, dst_repo: str, rows: List[Dict[str, Any]],
           samples: int = 4) -> Dict[str, Any]:
    """Open the copy with LeRobot and compare frames with the original (same state, same action,
    nearly the same pictures: the video was encoded again)."""
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    src = LeRobotDataset(src_repo, root=src_root, video_backend="pyav")
    dst = LeRobotDataset(dst_repo, root=dst_root, video_backend="pyav")
    moving = [r for r in rows if r.get("moves")]
    out: Dict[str, Any] = {"episodes": dst.meta.total_episodes, "frames": dst.meta.total_frames,
                           "expected_frames": sum(r["keep_to"] - r["keep_from"] + 1 for r in moving),
                           "checks": []}
    rng = np.random.default_rng(0)
    for new_ep in sorted(rng.choice(len(moving), size=min(samples, len(moving)), replace=False).tolist()):
        r = moving[new_ep]
        d0 = int(dst.meta.episodes[new_ep]["dataset_from_index"])
        s0 = int(src.meta.episodes[r["episode"]]["dataset_from_index"])
        n = r["keep_to"] - r["keep_from"] + 1
        for k in (0, n // 2, n - 1):
            a, b = dst[d0 + k], src[s0 + r["keep_from"] + k]
            img = {key: float((a[key] - b[key]).abs().mean()) * 255 for key in dst.meta.video_keys}
            out["checks"].append({"episode": r["episode"], "frame": r["keep_from"] + k,
                                  "state_equal": bool((a[STATE] == b[STATE]).all()),
                                  "action_equal": bool((a[ACTION] == b[ACTION]).all()),
                                  "task_equal": a["task"] == b["task"],
                                  "picture_mean_abs_diff_0_255": {k2: round(v, 2) for k2, v in img.items()}})
    return out


def main_from_config(cfg: Dict[str, Any], analyse_only: bool = False, keep_s: Optional[float] = None,
                     threshold: Optional[float] = None) -> int:
    from robot.config import resolve
    ds = cfg["dataset"]
    t = cfg.get("trim") or {}
    keep_s = float(t.get("keep_s", 0.5) if keep_s is None else keep_s)
    threshold = float(t.get("threshold", 1.0) if threshold is None else threshold)
    src_root = Path(str(ds["dir"])) / str(ds["name"])
    src_repo = f"{ds.get('repo_prefix', 'local')}/{ds['name']}"
    name = str(t.get("name") or f"{ds['name']}_trim")
    dst_root = resolve(str(t.get("dir", "datasets"))) / name
    dst_repo = f"{ds.get('repo_prefix', 'local')}/{name}"
    if not (src_root / "meta" / "info.json").exists():
        print(f"[ERROR] No dataset at {src_root}")
        return 1
    rows = idle_table(src_root, threshold, keep_s)
    s = summary(rows)
    print(f"Dataset (read only): {src_root}\nMoving = a joint more than {threshold} away from its rest value; "
          f"kept: {keep_s} s of rest before and after.\n")
    print_table(rows, s)
    report: Dict[str, Any] = {"source": str(src_root), "threshold": threshold, "keep_s": keep_s,
                              "summary": s, "episodes": rows}
    out = resolve("logs") / f"trim_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not analyse_only:
        print(f"\nWriting the trimmed copy to {dst_root} ...")
        report["written"] = trim(src_root, dst_root, src_repo, dst_repo, rows)
        print("Checking the copy against the original ...")
        report["verify"] = v = verify(src_root, dst_root, src_repo, dst_repo, rows)
        ok = v["frames"] == v["expected_frames"] and all(
            c["state_equal"] and c["action_equal"] and c["task_equal"]
            and max(c["picture_mean_abs_diff_0_255"].values()) < 8 for c in v["checks"])
        report["verify"]["ok"] = ok
        print(f"  {v['episodes']} episodes, {v['frames']} frames (expected {v['expected_frames']}); "
              f"state/action/task equal, picture difference "
              f"{max(max(c['picture_mean_abs_diff_0_255'].values()) for c in v['checks']):.1f} of 255 at most"
              f" -> {'OK' if ok else 'CHECK THIS'}")
        print(f"\nTrimmed dataset: {dst_root}\n  repo id (local only, nothing is uploaded): {dst_repo}")
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"Saved: {out}")
    return 0
