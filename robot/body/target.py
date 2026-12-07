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


# ==================================================== "point" targets (7 Dec) ===
# Pick from ANYWHERE: instead of "which hole" the model gets WHERE the pill is - its position in the
# overhead picture and how it lies - plus the bin. The robot's eyes find that position (OpenCV +
# VLM), so the same model can pick a pill in a hole, lying on the table or on top of the holder,
# once it has seen such pickings in its training data (python main.py record-anywhere).
#
#   target_x.pos, target_y.pos      pill centre in the overhead picture, 0..1 (x / width, y / height)
#   target_lie_c.pos, target_lie_s.pos   a pill lying on its side: cos / sin of TWICE the angle of its
#                                   long axis (a capsule looks the same turned by 180 degrees);
#                                   0, 0 = standing upright (in a hole)
#   target_bin_1.pos, ...           the bin, one-hot (as before)
POINT_KEYS = ["target_x.pos", "target_y.pos", "target_lie_c.pos", "target_lie_s.pos"]
IMAGE_SIZE = (640, 480)


def point_names(n_bins: int) -> List[str]:
    return POINT_KEYS + [f"target_bin_{b}.pos" for b in range(1, n_bins + 1)]


def point_vector(x: float, y: float, angle: Optional[float], bin_: int, n_bins: int,
                 size: Tuple[int, int] = IMAGE_SIZE) -> List[float]:
    import math
    if not 1 <= int(bin_) <= n_bins:
        raise ValueError(f"Bin must be 1..{n_bins}, got {bin_}")
    c = s = 0.0
    if angle is not None:
        c, s = math.cos(math.radians(2 * angle)), math.sin(math.radians(2 * angle))
    vec = [round(float(x) / size[0], 4), round(float(y) / size[1], 4), round(c, 4), round(s, 4)]
    vec += [1.0 if b == int(bin_) else 0.0 for b in range(1, n_bins + 1)]
    return vec


def spot_label(x: int, y: int, angle: Optional[float] = None) -> str:
    """How a point target travels through the hands and the runtime instead of a hole name."""
    return f"spot:{int(x)},{int(y)}" + (f",{float(angle):.0f}" if angle is not None else "")


def parse_spot(label: str) -> Optional[Tuple[int, int, Optional[float]]]:
    """'spot:320,250,35' -> (320, 250, 35.0); 'spot:320,250' -> (320, 250, None); else None."""
    m = re.match(r"^spot:(-?\d+),(-?\d+)(?:,(-?\d+(?:\.\d+)?))?$", str(label or "").strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), (float(m.group(3)) if m.group(3) is not None else None)


def is_point_dataset(names: List[str]) -> bool:
    return all(k in names for k in POINT_KEYS[:2])
