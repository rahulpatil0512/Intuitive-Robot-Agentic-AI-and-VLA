"""Run LeRobot 0.7's own training (lerobot-train) with ONE Windows fix: the `checkpoints/last` link.

    python -m robot.tools.train_launcher <the same arguments as lerobot-train>
    (python main.py train uses it on Windows by itself)

Why (27 Nov): after saving checkpoint 005000, lerobot-train makes `checkpoints/last` a SYMLINK.
Windows allows that only with admin rights or Developer Mode, so it stopped with
"WinError 1314: A required privilege is not held by the client" - after 2 h 13 min of training.
v1 had a local patch inside LeRobot 0.6.2 for this (docs/v1/...patch). v2 keeps LeRobot
unchanged; this launcher replaces only `update_last_checkpoint`:
  1. a symlink, if Windows allows it (as LeRobot does);
  2. otherwise a directory JUNCTION: needs no rights and reads like the folder itself.
Only an old LINK named `last` is ever removed (never a real folder, never checkpoint files).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def update_last_checkpoint(checkpoint_dir: Path) -> None:
    """Point `checkpoints/last` at `checkpoint_dir` (symlink, else junction)."""
    checkpoint_dir = Path(checkpoint_dir)
    last = checkpoint_dir.parent / "last"
    is_junction = getattr(last, "is_junction", lambda: False)()
    if last.is_symlink() or is_junction:
        try:
            last.unlink()                    # removes the link only, never the folder it points to
        except OSError:
            os.rmdir(last)                   # a junction: rmdir removes the link, not the target's files
    elif last.exists():
        raise FileExistsError(f"{last} is a real folder, not a link. Not replaced: move it yourself.")
    try:
        last.symlink_to(checkpoint_dir.relative_to(checkpoint_dir.parent), target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        import _winapi
        _winapi.CreateJunction(str(checkpoint_dir.resolve()), str(last))


def patch() -> None:
    """Replace the function in LeRobot's module AND where lerobot_train imported it."""
    import lerobot.common.train_utils as train_utils
    import lerobot.scripts.lerobot_train as lerobot_train
    train_utils.update_last_checkpoint = update_last_checkpoint
    lerobot_train.update_last_checkpoint = update_last_checkpoint


def main() -> None:
    patch()
    import lerobot.scripts.lerobot_train as lerobot_train
    sys.argv[0] = "lerobot-train"
    lerobot_train.main()


if __name__ == "__main__":
    main()
