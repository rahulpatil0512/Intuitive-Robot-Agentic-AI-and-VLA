"""Pick from ANYWHERE: datasets with POINT targets (where the pill is), and the recording for them.

    python main.py record-anywhere --count 10      record pickings of pills lying anywhere (leader arm)
    python main.py make-point-dataset              hole recordings + anywhere recordings -> one
                                                   training dataset with point targets

Why
---
The first models got "which hole" as 4 numbers, so they can only ever pick from those 4 holes.
A point model gets WHERE the pill is (x, y in the overhead picture) and how it lies, plus the bin
(robot/body/target.py). The robot's eyes find that point for any pill they see, so one model can
pick a pill standing in a hole, lying on the table or lying on top of the holder - for the places
and poses it has seen in its training data. That data:

  * the existing hole recordings: their point is the hole's centre (scene.json), pose "standing"
  * new "anywhere" recordings: put ONE pill somewhere (on the table near the holder, lying on top
    of the holder, between the holder and the bins ...), then pick it with the leader arm into the
    bin the plan says. Its point is found AUTOMATICALLY afterwards: the pill that is there in the
    episode's first overhead picture and gone in its last one.

The originals are never changed: every step writes a new dataset folder.
"""
from __future__ import annotations

import json
import random
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from robot.body.target import parse_task, point_names, point_vector

STATE = "observation.state"
TMP = "observation.state_with_point"
ANYWHERE_TASK = "Pick the pill and place it in bin {bin}."
# suggestions for the person recording: where to put the pill (varied, inside the arm's reach)
PLACES = [
    "lying on the table, a hand's width LEFT of the holder",
    "lying on the table, a hand's width in FRONT of the holder (towards the camera's bottom edge)",
    "lying on the table, between the holder and the bins",
    "lying ON TOP of the holder, in its middle (not in a hole)",
    "lying on the table, close to bin {bin} (not in it)",
    "standing upright on the table, left of the holder",
    "lying on the table, diagonal, half-way between the arm's base and the holder",
    "lying on the table, in front of the bins",
]


# ================================================================ detection ===
def find_picked(eyes: Any, first_bgr, last_bgr, max_px: int = 22) -> Optional[Dict[str, Any]]:
    """The pill that is in the FIRST overhead picture and gone in the LAST one = the picked pill.
    Holes count too (a hole recording has its pill in a hole). None = not exactly one such pill."""
    def pills(img) -> List[Dict[str, Any]]:
        holes, _, _ = eyes.measure(img)
        out = [{"x": int(eyes.map.holes[h.name][0]), "y": int(eyes.map.holes[h.name][1]), "angle": None,
                "color": h.color, "where": f"the {h.name} hole", "hole": h.name}
               for h in holes if h.occupied]
        for s in eyes.find_spots(img):
            if s.where.startswith("bin"):
                continue
            out.append({"x": s.x, "y": s.y, "angle": s.angle if s.pose == "lying" else None,
                        "color": s.color, "where": s.place(), "hole": ""})
        return out
    before, after = pills(first_bgr), pills(last_bgr)
    gone = [p for p in before if not any(
        q["color"] == p["color"] and (q["x"] - p["x"]) ** 2 + (q["y"] - p["y"]) ** 2 <= max_px ** 2 for q in after)]
    return gone[0] if len(gone) == 1 else None


def _bgr(frame) -> Any:
    import cv2
    import numpy as np
    arr = frame.permute(1, 2, 0).numpy() if hasattr(frame, "permute") else frame
    arr = (arr * 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if arr.shape[:2] != (480, 640):
        arr = cv2.resize(arr, (640, 480))
    return arr


# ============================================================== conversion ===
def to_points(cfg: Dict[str, Any], src_root: Path, dst_root: Path, repo_id: str) -> Dict[str, Any]:
    """One recorded dataset (with or without the hole numbers) -> a copy with POINT targets.
    Hole episodes: the hole's centre. Other episodes: the picked pill, found in the pictures."""
    import numpy as np
    import pandas as pd
    from lerobot.datasets.dataset_tools import modify_features, modify_tasks, recompute_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from robot.senses.perception import Eyes

    src_root, dst_root = Path(src_root), Path(dst_root)
    if dst_root.exists():
        raise FileExistsError(f"{dst_root} already exists. Delete or rename it first.")
    tmp_root = dst_root.with_name(dst_root.name + "_tmp")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    holes = list(cfg["scene"]["holes"])
    n_bins = int(cfg["scene"]["bins"])
    src = LeRobotDataset(repo_id, root=src_root)
    names = list(src.meta.features[STATE].get("names") or [])
    joints = [n for n in names if not n.startswith("target_")]
    keep = [names.index(n) for n in joints]
    eyes = Eyes(cfg, None)
    cam = "observation.images." + str(cfg["cameras"].get("overhead_name", "camera1"))
    data_files = sorted((src.root / "data").glob("*/*.parquet"))
    frames = pd.concat([pd.read_parquet(f, columns=["episode_index", "task_index", STATE]) for f in data_files],
                       ignore_index=True)
    task_text = {int(row["task_index"]): str(text) for text, row in src.meta.tasks.iterrows()}
    ep_task = {int(e): int(t) for e, t in frames.groupby("episode_index")["task_index"].first().items()}
    target: Dict[int, Tuple[float, float, Optional[float], int]] = {}
    found: Dict[int, str] = {}
    failed: List[int] = []
    points = json.loads(Path(eyes.map.path).read_text(encoding="utf-8"))["holes"]
    for ep in sorted(ep_task):
        text = task_text.get(ep_task[ep], "")
        m = re.search(r"\bbin\s*(\d+)", text.lower())
        bin_ = int(m.group(1)) if m else None
        parsed = parse_task(text, holes)
        if parsed is not None:
            x, y = points[parsed[0]]
            target[ep] = (x, y, None, parsed[1])
            found[ep] = f"the {parsed[0]} hole (from the sentence)"
            continue
        a = int(src.meta.episodes[ep]["dataset_from_index"])
        b = int(src.meta.episodes[ep]["dataset_to_index"]) - 1
        p = find_picked(eyes, _bgr(src[a][cam]), _bgr(src[b][cam]))
        if p is None or bin_ is None or not 1 <= bin_ <= n_bins:
            failed.append(ep)
            continue
        target[ep] = (p["x"], p["y"], p["angle"], bin_)
        found[ep] = f"{p['color']} pill {p['where']} at ({p['x']}, {p['y']})" + (
            f", lying at {p['angle']:.0f} deg" if p["angle"] is not None else "")
    if failed:
        raise ValueError(
            f"No single picked pill found in episodes {failed} (or no bin in their sentence). Check those "
            "recordings (python main.py mark-bad <n> for bad takes) - every episode needs ONE pill that is "
            "there at the start and gone at the end.")
    state = np.stack(frames[STATE].to_numpy()).astype(np.float32)[:, keep]
    extra = np.array([point_vector(*target[int(e)][:3], target[int(e)][3], n_bins) for e in frames["episode_index"]],
                     dtype=np.float32)
    full = np.concatenate([state, extra], axis=1)
    all_names = joints + point_names(n_bins)
    feature = {"dtype": "float32", "shape": [len(all_names)], "names": all_names}
    step1 = modify_features(src, add_features={TMP: (full, dict(feature))}, remove_features=STATE,
                            output_dir=tmp_root, repo_id=repo_id)
    step2 = modify_features(step1, add_features={STATE: (full, dict(feature))}, remove_features=TMP,
                            output_dir=dst_root, repo_id=repo_id)
    shutil.rmtree(tmp_root, ignore_errors=True)
    # one sentence per bin for every episode: WHERE comes from the numbers, not from the words
    modify_tasks(step2, episode_tasks={ep: ANYWHERE_TASK.format(bin=t[3]) for ep, t in target.items()})
    recompute_stats(step2)
    out = LeRobotDataset(repo_id, root=dst_root)
    if int(out.meta.features[STATE]["shape"][0]) != len(all_names):
        raise RuntimeError("Conversion check failed: wrong state size")
    return {"episodes": out.meta.total_episodes, "names": all_names, "found": found, "root": str(dst_root)}


def make_point_dataset(cfg: Dict[str, Any], sources: List[str], out_name: str) -> int:
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from robot.config import resolve
    prefix = cfg["dataset"].get("repo_prefix", "local")
    out_dir = resolve(str((cfg.get("trim") or {}).get("dir", "datasets"))) / out_name
    if out_dir.exists():
        print(f"{out_dir} already exists. Delete or rename it first (nothing was changed).")
        return 1
    parts = []
    for src in sources:
        src_root = resolve(src)
        dst = out_dir.with_name(f"{src_root.name}_point")
        if not dst.exists():
            print(f"Point targets for {src_root.name} -> {dst.name} ...")
            res = to_points(cfg, src_root, dst, f"{prefix}/{dst.name}")
            print(f"  {res['episodes']} episodes. Where the pill was:")
            for ep, what in sorted(res["found"].items()):
                print(f"    episode {ep:>3}: {what}")
        parts.append(LeRobotDataset(f"{prefix}/{dst.name}", root=dst))
    if len(parts) == 1:
        shutil.copytree(parts[0].root, out_dir)
    else:
        print(f"Merging {len(parts)} datasets -> {out_dir.name} ...")
        merge_datasets(parts, output_repo_id=f"{prefix}/{out_name}", output_dir=out_dir)
    print(f"\nDone: {out_dir}\nTrain on it (asks first, uses a GPU for hours):")
    print(f"  python main.py train --model act --dataset {out_name} --gpu 1")
    return 0


# ================================================================ recording ===
def recording_plan(n: int, n_bins: int, seed: int = 11) -> List[Dict[str, Any]]:
    rnd = random.Random(seed)
    plan = []
    for i in range(n):
        b = 1 + i % n_bins
        place = PLACES[(i // n_bins) % len(PLACES)].format(bin=b)
        plan.append({"n": i + 1, "bin": b, "place": place, "color": rnd.choice(["red", "blue"])})
    return plan


def cmd_record_anywhere(cfg: Dict[str, Any], count: int = 0, name: str = "") -> int:
    """Record pickings of pills lying ANYWHERE (leader arm), into a new dataset."""
    from robot.tools.lerobot_cli import LeRobot
    lr = LeRobot(cfg)
    name = name or f"{cfg['dataset'].get('recorded_name', 'intuitive_pills')}_anywhere"
    lr.root = lr.root.parent / name
    lr.repo_id = f"{cfg['dataset'].get('repo_prefix', 'local')}/{name}"
    done = lr.total_episodes()
    total = count or 40
    plan = recording_plan(max(total, done + 1), int(cfg["scene"]["bins"]))
    print(f"\nRecording into {lr.root}  ({done} episodes there already)")
    print("Each episode: ONE pill on the table (the holder empty, the bins as they are), then pick it")
    print("with the leader arm into the bin and go back to the rest pose.")
    print("Keys while recording: RIGHT ARROW = finish   LEFT ARROW = again   ESC = stop\n")
    for row in plan[done:total]:
        print(f"================ Episode {row['n']} of {total} ================")
        print(f"  Put a {row['color']} pill {row['place']}.  Then pick it into BIN {row['bin']}.")
        answer = input("ENTER = record   s = skip   q = quit : ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        ok = lr.record(ANYWHERE_TASK.format(bin=row["bin"]))
        print("Saved." if ok else "No episode was saved (stopped or error).")
    print(f"\n{lr.total_episodes()} episodes in {lr.root}.")
    print("Next:  python main.py make-point-dataset")
    return 0
