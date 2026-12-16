"""Intuitive Robot - talk to a robot arm that sorts pills by colour.

    conda activate robot_v2
    python main.py              the app window: loads everything, then talk or type
    python main.py --help       every command (setup, data, training, tests)

The code is in robot/:  app (the running robot and its window), brain (understands and plans),
body (the arm), senses (ears, mouth, eyes), tools (data, training, offline checks).
"""
import os
import sys
from pathlib import Path

# The arm's calibration (follower.json, leader.json) ALWAYS comes from LeRobot's standard folder,
# whatever the terminal has set. 14 Dec 2026: a leftover HF_LEROBOT_HOME from a training script
# pointed LeRobot to E:\Rahul\model, it found no calibration there and started a NEW one (the
# gripper got a 5-step range). Must be set before lerobot is imported.
os.environ["HF_LEROBOT_CALIBRATION"] = str(Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
