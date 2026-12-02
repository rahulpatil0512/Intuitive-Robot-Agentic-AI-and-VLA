"""The recording plan: which hole and which bin in each of the 40 episodes.

What the VLA learns here: HOW to pick a pill out of a named hole and drop it
into a named bin. It does NOT learn colours. The sentence saved with every
episode has no colour in it:

    "Pick the pill from the top left hole and place it in bin 2."

Finding the pill (which colour, which hole) is the job of the VLM + OpenCV +
agent at runtime. That is why any pill, even a new colour, can be used later.

Why the plan looks like this:
  * Other pills stay in the holder. Otherwise the VLA learns "grab the only
    thing there" and ignores the hole in the sentence.
  * Pill colours are mixed and changed between blocks, so the VLA cannot link a
    hole to a colour. The colours shown are only a suggestion.
  * Each hole 10 times, and each hole into each bin 5 times.
  * clearing block: start with a full holder, pick one pill after the other and
    do NOT put them back (the holder gets emptier, like in real use).
  * restore block: put the picked pill back after each episode (same picture,
    different sentence -> the VLA must listen to the sentence).
"""
from __future__ import annotations

import csv
import json
import random
from typing import Any, Dict, List, Optional

from robot.config import resolve

FIELDS = ["id", "block", "block_type", "layout", "target_hole", "bin", "prompt"]


def make_plan(cfg: Dict[str, Any], prompt_template: Optional[str] = None) -> List[Dict[str, Any]]:
    holes: List[str] = list(cfg["scene"]["holes"])
    colors: List[str] = list(cfg["scene"].get("pill_colors") or ["pill"])
    n_bins = int(cfg["scene"]["bins"])
    total = int(cfg["dataset"].get("episodes", 40))
    template = prompt_template or str(cfg["vla"]["prompt"])
    rng = random.Random(int(cfg["dataset"].get("seed", 7)))
    n_blocks = -(-total // len(holes))           # every block picks every hole once

    def bin_for(hole: str, block: int) -> int:
        """Every group of <n_bins> blocks sends each hole once into each bin, and every
        block uses all bins equally. Only depends on the seed and the block number,
        so a longer plan keeps the first episodes exactly as they were."""
        group, step = divmod(block, n_bins)
        g_rng = random.Random(f"{cfg['dataset'].get('seed', 7)}-bins-{group}")
        shuffled = list(holes)
        g_rng.shuffle(shuffled)
        start = g_rng.randrange(n_bins)
        return (start + shuffled.index(hole) + step) % n_bins + 1

    plan: List[Dict[str, Any]] = []
    for b in range(n_blocks):
        clearing = b % 2 == 0
        # suggested colours: a fresh mix every block (repeat colours if fewer than holes)
        pool = (colors * len(holes))[:max(len(holes), len(colors))]
        rng.shuffle(pool)
        present = {h: pool[i] for i, h in enumerate(holes)}
        order = list(holes)
        rng.shuffle(order)
        for hole in order:
            if len(plan) >= total:
                break
            bin_ = bin_for(hole, b)
            plan.append({
                "id": len(plan) + 1, "block": b + 1,
                "block_type": "clearing" if clearing else "restore",
                "layout": json.dumps({h: present.get(h, "") for h in holes}),
                "target_hole": hole, "bin": bin_,
                "prompt": template.format(hole=hole, bin=bin_, color="", pill="pill"),
            })
            if clearing:
                present.pop(hole)
    return plan


class PlanStore:
    """The plan (CSV) and the recording progress (JSON) on disk."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        folder = resolve("data")
        self.plan_file = folder / f"episode_plan_{cfg['dataset']['name']}.csv"
        self.progress_file = folder / f"recording_progress_{cfg['dataset']['name']}.json"

    def exists(self) -> bool:
        return self.plan_file.exists()

    def create(self) -> List[Dict[str, Any]]:
        plan = make_plan(self.cfg)
        self.plan_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.plan_file, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(plan)
        return self.load()

    def load(self) -> List[Dict[str, Any]]:
        with open(self.plan_file, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            r["id"], r["block"], r["bin"] = int(r["id"]), int(r["block"]), int(r["bin"])
            r["layout"] = json.loads(r["layout"])
        return rows

    # progress: {"<plan id>": {"episode": <index in dataset>, "status": "ok"|"bad"}} ...
    def progress(self) -> Dict[str, Any]:
        if not self.progress_file.exists():
            return {"takes": []}
        return json.loads(self.progress_file.read_text(encoding="utf-8"))

    def add_take(self, plan_id: int, episode: int) -> None:
        prog = self.progress()
        prog["takes"].append({"plan_id": plan_id, "episode": episode, "status": "ok"})
        self.progress_file.write_text(json.dumps(prog, indent=2), encoding="utf-8")

    def mark_bad(self, episode: int) -> bool:
        prog = self.progress()
        hit = False
        for t in prog["takes"]:
            if t["episode"] == episode:
                t["status"], hit = "bad", True
        self.progress_file.write_text(json.dumps(prog, indent=2), encoding="utf-8")
        return hit

    def done_ids(self) -> List[int]:
        return [t["plan_id"] for t in self.progress()["takes"] if t["status"] == "ok"]

    def good_episodes(self) -> List[int]:
        return sorted(t["episode"] for t in self.progress()["takes"] if t["status"] == "ok")

    def bad_episodes(self) -> List[int]:
        return sorted(t["episode"] for t in self.progress()["takes"] if t["status"] == "bad")

    def todo(self) -> List[Dict[str, Any]]:
        done = set(self.done_ids())
        return [r for r in self.load() if r["id"] not in done]


def scene_text(row: Dict[str, Any], prev: Optional[Dict[str, Any]] = None) -> str:
    """Plain instructions for the person who sets up the table."""
    lines = []
    same_block = prev is not None and prev["block"] == row["block"]
    if not same_block:
        lines.append(f"  NEW BLOCK {row['block']} ({row['block_type']}). Fill the holder like this")
        lines.append("  (colours are only a suggestion - any pills, just keep mixing them):")
    elif row["block_type"] == "clearing":
        lines.append("  Same block: do NOT put the last pill back. The holder now looks like this:")
    else:
        lines.append("  Same block: put the last pill BACK in its hole. The holder looks like this:")
    for hole, color in row["layout"].items():
        mark = "   <-- TARGET" if hole == row["target_hole"] else ""
        lines.append(f"      {hole:<13} : {color if color else '(empty)'}{mark}")
    lines.append("  Both bins must be EMPTY. Arm in the rest pose.")
    lines.append(f"  TASK: pick the pill from the {row['target_hole'].upper()} hole -> BIN {row['bin']}")
    lines.append(f"  Sentence saved with this episode: \"{row['prompt']}\"")
    return "\n".join(lines)


def balance_report(plan: List[Dict[str, Any]]) -> str:
    def count(key) -> Dict[Any, int]:
        out: Dict[Any, int] = {}
        for r in plan:
            k = key(r)
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: str(kv[0])))
    pills = count(lambda r: sum(1 for c in (r["layout"] if isinstance(r["layout"], dict)
                                            else json.loads(r["layout"])).values() if c))
    pairs = count(lambda r: f"{r['target_hole']}->bin {r['bin']}")
    return (f"  episodes          : {len(plan)}\n"
            f"  per hole          : {count(lambda r: r['target_hole'])}\n"
            f"  per bin           : {count(lambda r: r['bin'])}\n"
            f"  per hole and bin  : {pairs}\n"
            f"  pills in holder   : {pills}")
