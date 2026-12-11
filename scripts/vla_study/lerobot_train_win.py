"""Run lerobot_train on Windows without admin rights.

After each checkpoint LeRobot points `checkpoints/last` at it with a symlink. Creating symlinks on
Windows needs admin rights or Developer Mode, otherwise training dies with
"OSError: [WinError 1314] A required privilege is not held by the client" right after the first
checkpoint has been saved. This launcher swaps that one step for a directory junction, which works
for a normal user and is followed transparently by every program. LeRobot itself is not modified.

Usage: same arguments as `python -m lerobot.scripts.lerobot_train`.
"""

import os
import sys
from pathlib import Path


def update_last_checkpoint_junction(checkpoint_dir: Path) -> None:
    """Point `checkpoints/last` at checkpoint_dir using a junction (no admin rights needed)."""
    import _winapi

    checkpoint_dir = Path(checkpoint_dir)
    last = checkpoint_dir.parent / "last"
    if last.is_symlink() or last.is_junction():
        os.rmdir(last) if last.is_junction() else last.unlink()  # removes only the link
    elif last.exists():
        raise RuntimeError(f"{last} exists and is a real folder, not a link; refusing to touch it.")
    _winapi.CreateJunction(str(checkpoint_dir.resolve()), str(last))


def main() -> None:
    import lerobot.common.train_utils as train_utils
    import lerobot.scripts.lerobot_train as lerobot_train

    if os.name == "nt":
        train_utils.update_last_checkpoint = update_last_checkpoint_junction
        lerobot_train.update_last_checkpoint = update_last_checkpoint_junction
    sys.argv[0] = lerobot_train.__file__
    lerobot_train.main()


if __name__ == "__main__":  # guard needed: DataLoader workers re-import this file on Windows
    main()
