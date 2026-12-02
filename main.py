"""Intuitive Robot - talk to a robot arm that sorts pills by colour.

    conda activate robot_v2
    python main.py              the app window: loads everything, then talk or type
    python main.py --help       every command (setup, data, training, tests)

The code is in robot/:  app (the running robot and its window), brain (understands and plans),
body (the arm), senses (ears, mouth, eyes), tools (data, training, offline checks).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
