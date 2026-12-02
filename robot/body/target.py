"""Target signal for the VLA: which hole and which bin, as six extra numbers.

Why this exists
---------------
The first smolVLA model ignored the sentence. "top left / bin 1" and
"bottom right / bin 2" differ by two or three words, and with 48 episodes the
model learned one movement and repeated it. It also learned that the arm
position (the 6 joint values) tells it the most.

So we give the target to the model in that channel: six extra numbers next to
the 6 joint values.

    target_top_left.pos  target_top_right.pos  target_bottom_left.pos
    target_bottom_right.pos  target_bin_1.pos  target_bin_2.pos

Exactly one hole number and one bin number are 1, the rest 0.
Example: "bottom left -> bin 2" = [0, 0, 1, 0, 0, 1].

The names end with ".pos" on purpose: LeRobot only passes observation values
whose names end with ".pos" to the model as robot state.

Used in two places that must agree:
  * robot/tools/target_dataset.py adds the numbers to the recorded episodes (training)
  * plugins/so101_target adds the same numbers while the arm runs (runtime)
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def target_names(holes: List[str], n_bins: int) -> List[str]:
    return ([f"target_{slug(h)}.pos" for h in holes]
            + [f"target_bin_{b}.pos" for b in range(1, n_bins + 1)])


def target_vector(hole: str, bin_: int, holes: List[str], n_bins: int) -> List[float]:
    key = slug(hole)
    slugs = [slug(h) for h in holes]
    if key not in slugs:
        raise ValueError(f"Unknown hole '{hole}'. Known holes: {holes}")
    if not 1 <= int(bin_) <= n_bins:
        raise ValueError(f"Bin must be 1..{n_bins}, got {bin_}")
    vec = [0.0] * (len(holes) + n_bins)
    vec[slugs.index(key)] = 1.0
    vec[len(holes) + int(bin_) - 1] = 1.0
    return vec


def target_dict(hole: str, bin_: int, holes: List[str], n_bins: int) -> Dict[str, float]:
    return dict(zip(target_names(holes, n_bins), target_vector(hole, bin_, holes, n_bins)))


def parse_task(task: str, holes: List[str]) -> Optional[Tuple[str, int]]:
    """'Pick the pill from the top left hole and place it in bin 2.' -> ('top left', 2)."""
    text = " " + re.sub(r"\s+", " ", task.lower()) + " "
    found = [h for h in sorted(holes, key=len, reverse=True) if f" {h.lower()} " in text]
    m = re.search(r"\bbin\s*(\d+)", text)
    if not found or not m:
        return None
    return found[0], int(m.group(1))
