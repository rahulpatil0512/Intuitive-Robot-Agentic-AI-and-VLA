"""Make a copy of the recorded dataset with the target numbers added to the state.

    python main.py make-target-dataset

Your original recording is NOT changed. A new folder is written next to it:

    ...\\Recorded_Data\\intuitive_pills_48          (original, untouched)
    ...\\Recorded_Data\\intuitive_pills_48_target   (new: state has 12 numbers)

Each frame's state gets six numbers that say which hole and which bin the
episode was about (read from the sentence saved with the episode). The videos
are copied unchanged, so this takes about a minute, not hours.

Needs LeRobot (run it in the same conda env you train with).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

from robot.body.target import parse_task, target_names, target_vector

STATE = "observation.state"
TMP = "observation.state_with_target"


def convert(src_root: Path, dst_root: Path, repo_id: str, holes: List[str], n_bins: int,
            prompt: str = "Pick the pill from the {hole} hole and place it in bin {bin}.") -> Dict[str, Any]:
    import numpy as np
    from lerobot.datasets.dataset_tools import modify_features, recompute_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src_root, dst_root = Path(src_root), Path(dst_root)
    if not (src_root / "meta" / "info.json").exists():
        raise FileNotFoundError(f"No LeRobot dataset in {src_root}")
    if dst_root.exists():
        raise FileExistsError(f"{dst_root} already exists. Delete or rename it first.")
    tmp_root = dst_root.with_name(dst_root.name + "_tmp")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)

    src = LeRobotDataset(repo_id, root=src_root)
    info = src.meta.features[STATE]
    joint_names = list(info.get("names") or [])
    if len(joint_names) != int(info["shape"][0]):
        raise ValueError(f"Unexpected state names in the dataset: {joint_names}")
    if any(n.startswith("target_") for n in joint_names):
        raise ValueError("This dataset already contains the target numbers.")

    # Which target does every episode have? Read it from the saved sentence.
    import pandas as pd
    data_files = sorted((src.root / "data").glob("*/*.parquet"))
    frames = pd.concat([pd.read_parquet(f, columns=["episode_index", "task_index", STATE])
                        for f in data_files], ignore_index=True)
    task_text = {int(row["task_index"]): str(text) for text, row in src.meta.tasks.iterrows()}
    episodes = sorted(int(e) for e in frames["episode_index"].unique())
    ep_task = {int(e): int(t) for e, t in
               frames.groupby("episode_index")["task_index"].first().items()}
    known: Dict[int, Tuple[str, int]] = {}
    unknown: List[int] = []
    for ep in episodes:
        parsed = parse_task(task_text.get(ep_task[ep], ""), holes)
        if parsed is not None and 1 <= parsed[1] <= n_bins:
            known[ep] = parsed
        else:
            unknown.append(ep)

    # Episodes with an empty or unreadable sentence: use the recording order
    # (command 1 = first hole / bin 1, command 2 = first hole / bin 2, ...).
    # Only allowed if EVERY readable episode agrees with that order.
    pairs = [(h, b) for h in holes for b in range(1, n_bins + 1)]
    filled: Dict[int, Tuple[str, int]] = {}
    if unknown:
        per = len(episodes) // len(pairs) if len(episodes) % len(pairs) == 0 else 0
        by_order = {ep: pairs[i // per] for i, ep in enumerate(episodes)} if per else {}
        clash = [ep for ep, t in known.items() if by_order.get(ep) != t]
        if not by_order or clash:
            lines = [f"  episode {ep:>2}: {task_text.get(ep_task[ep], '')!r}" for ep in episodes]
            raise ValueError(
                f"{len(unknown)} episodes have an empty or unreadable sentence: {unknown}\n"
                "Their target cannot be recovered from the recording order, because "
                + ("the episode count does not fit 6 per command." if not by_order else
                   f"these readable episodes do not match that order: {clash}.")
                + "\nSaved sentence of every episode:\n" + "\n".join(lines))
        filled = {ep: by_order[ep] for ep in unknown}
    target_of = {**known, **filled}

    state = np.stack(frames[STATE].to_numpy()).astype(np.float32)
    extra = np.array([target_vector(*target_of[int(e)], holes, n_bins)
                      for e in frames["episode_index"]], dtype=np.float32)
    full = np.concatenate([state, extra], axis=1)
    names = joint_names + target_names(holes, n_bins)
    feature = {"dtype": "float32", "shape": [len(names)], "names": names}

    # LeRobot cannot replace a feature in place, so: state -> tmp name -> state.
    step1 = modify_features(src, add_features={TMP: (full, dict(feature))},
                            remove_features=STATE, output_dir=tmp_root, repo_id=repo_id)
    step2 = modify_features(step1, add_features={STATE: (full, dict(feature))},
                            remove_features=TMP, output_dir=dst_root, repo_id=repo_id)
    shutil.rmtree(tmp_root, ignore_errors=True)
    recompute_stats(step2)
    if filled:
        # Also repair the missing sentences in the NEW copy, so training sees the right words.
        from lerobot.datasets.dataset_tools import modify_tasks
        modify_tasks(step2, episode_tasks={ep: prompt.format(hole=h, bin=b, color="")
                                           for ep, (h, b) in filled.items()})

    # check the result instead of trusting it
    out = LeRobotDataset(repo_id, root=dst_root)
    shape = out.meta.features[STATE]["shape"]
    stats_mean = np.asarray(out.meta.stats[STATE]["mean"])
    sample = out[0][STATE].numpy()
    if int(shape[0]) != len(names) or stats_mean.shape[0] != len(names) or sample.shape[0] != len(names):
        raise RuntimeError(f"Conversion check failed: shape={shape}, stats={stats_mean.shape}, "
                           f"sample={sample.shape}")
    per_target: Dict[str, int] = {}
    for ep in range(out.meta.total_episodes):
        first = out.meta.episodes[ep]["dataset_from_index"]
        vec = out[int(first)][STATE].numpy()[len(joint_names):]
        hole = holes[int(vec[:len(holes)].argmax())]
        bin_ = int(vec[len(holes):].argmax()) + 1
        per_target[f"{hole} -> bin {bin_}"] = per_target.get(f"{hole} -> bin {bin_}", 0) + 1
    return {"episodes": out.meta.total_episodes, "frames": out.meta.total_frames,
            "state_size": int(shape[0]), "names": names, "per_target": per_target,
            "root": str(dst_root), "filled": {int(k): v for k, v in filled.items()},
            "tasks_after": sorted(str(t) for t in out.meta.tasks.index)}


def main_from_config(cfg: Dict[str, Any], src: str, dst: str = "", repo_id: str = "") -> int:
    from robot.config import resolve
    src_root = resolve(src)
    dst_root = resolve(dst) if dst else src_root.with_name(src_root.name + "_target")
    info = json.loads((src_root / "meta" / "info.json").read_text(encoding="utf-8"))
    repo = repo_id or f"{cfg['dataset'].get('repo_prefix', 'local')}/{dst_root.name}"
    print(f"Source : {src_root}  ({info.get('total_episodes')} episodes)")
    print(f"Output : {dst_root}")
    result = convert(src_root, dst_root, repo, list(cfg["scene"]["holes"]), int(cfg["scene"]["bins"]),
                     prompt=str(cfg["vla"]["prompt"]))
    if result["filled"]:
        print(f"\nNOTE: {len(result['filled'])} episodes had an EMPTY saved sentence. Their target was")
        print("recovered from the recording order (same number of episodes per command), which matched every")
        print("other episode. Their sentence was repaired in the new copy:")
        for ep, (h, b) in sorted(result["filled"].items()):
            print(f"  episode {ep:>2} -> {h} -> bin {b}")
    print(f"\nDone. {result['episodes']} episodes, {result['frames']} frames, "
          f"state now has {result['state_size']} numbers:")
    print("  " + ", ".join(result["names"]))
    print("Episodes per target (should be 6 each):")
    for k, v in sorted(result["per_target"].items()):
        print(f"  {k:<26} {v}")
    print(f"Sentences now in the dataset ({len(result['tasks_after'])}, should be {len(result['per_target'])}):")
    for t in result["tasks_after"]:
        print(f"  {t!r}")
    return 0
