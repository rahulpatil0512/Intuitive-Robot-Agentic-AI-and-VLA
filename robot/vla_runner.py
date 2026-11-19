"""Run the trained VLA for ONE pick-and-place, with the target given as numbers.

    python -m robot.vla_runner --hole "top left" --bin 2 -- <normal lerobot-rollout options>

This is `lerobot-rollout` with three small additions:

1. Target numbers. Six numbers (which hole, which bin) are added to the arm
   state every frame, exactly like in the converted training data
   (see robot/target.py). This is what tells the model where to go.
2. Auto stop. The arm stops as soon as it has left its start pose and come
   back to it. Without this, the arm keeps going after the job is done
   (you saw it reach into the empty hole again).
3. The six numbers are removed again before anything is sent to the motors.

Everything else (timing, cameras, model loading, returning to the start pose
at the end) is LeRobot's own code, unchanged.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import Any, Dict, List, Optional

from robot.target import target_dict, target_names

log = logging.getLogger("vla_runner")

DEFAULT_HOLES = ["top left", "top right", "bottom left", "bottom right"]


class AutoStop:
    """Decides when one pick-and-place is finished.

    Finished = the arm moved away from where it started (by more than `leave`)
    and then stayed close to the start pose (within `back`) for `hold_s`,
    and at least `min_s` seconds have passed. Joint units are LeRobot's
    (about -100..100), the gripper is ignored.
    """

    def __init__(self, leave: float = 15.0, back: float = 6.0, hold_s: float = 1.0,
                 min_s: float = 6.0, enabled: bool = True) -> None:
        self.leave, self.back, self.hold_s, self.min_s = leave, back, hold_s, min_s
        self.enabled = enabled
        self.home: Optional[List[float]] = None
        self.t0: Optional[float] = None
        self.left = False
        self.close_since: Optional[float] = None
        self.max_away = 0.0

    def update(self, joints: List[float], now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        if self.home is None:
            self.home, self.t0 = list(joints), now
            return False
        away = max(abs(a - b) for a, b in zip(joints, self.home))
        self.max_away = max(self.max_away, away)
        if away > self.leave:
            self.left = True
        if not (self.enabled and self.left) or now - self.t0 < self.min_s:
            self.close_since = None
            return False
        if away <= self.back:
            self.close_since = self.close_since if self.close_since is not None else now
            return now - self.close_since >= self.hold_s
        self.close_since = None
        return False


STATE: Dict[str, Any] = {"target": {}, "ctx": None, "stop": None, "stopped_early": False}


def install_patches(target: Dict[str, float], stop: AutoStop) -> None:
    """Teach LeRobot's SO-101 robot class about the six target numbers."""
    from lerobot.robots.so_follower.so_follower import SOFollower
    from lerobot.rollout.strategies.base import BaseStrategy

    STATE["target"], STATE["stop"] = dict(target), stop
    names = list(target)

    original_features = SOFollower.__dict__["observation_features"]
    original_get = SOFollower.get_observation
    original_send = SOFollower.send_action
    original_setup = BaseStrategy.setup

    def observation_features(self):
        base = original_features.__get__(self, SOFollower) if hasattr(original_features, "__get__") \
            else original_features
        motors = {k: v for k, v in base.items() if not isinstance(v, tuple)}
        cameras = {k: v for k, v in base.items() if isinstance(v, tuple)}
        return {**motors, **{n: float for n in names}, **cameras}

    def get_observation(self):
        obs = original_get(self)
        joints = [float(v) for k, v in obs.items()
                  if k.endswith(".pos") and not k.startswith("gripper") and not k.startswith("target_")]
        obs.update(STATE["target"])
        ctx = STATE["ctx"]
        if STATE["stop"].update(joints) and ctx is not None and not STATE["stopped_early"]:
            STATE["stopped_early"] = True
            log.info("Arm is back in its start pose - task finished, stopping.")
            ctx.runtime.shutdown_event.set()
        return obs

    def send_action(self, action):
        clean = {k: v for k, v in action.items() if not k.startswith("target_")}
        return original_send(self, clean)

    def setup(self, ctx):
        STATE["ctx"] = ctx
        return original_setup(self, ctx)

    SOFollower.observation_features = property(observation_features)
    SOFollower.get_observation = get_observation
    SOFollower.send_action = send_action
    BaseStrategy.setup = setup


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        cut = argv.index("--")
        own, rollout_args = argv[:cut], argv[cut + 1:]
    else:
        own, rollout_args = argv, []
    ap = argparse.ArgumentParser(description="Run the VLA once with a target hole and bin.")
    ap.add_argument("--hole", required=True)
    ap.add_argument("--bin", type=int, required=True)
    ap.add_argument("--holes", default=json.dumps(DEFAULT_HOLES),
                    help="JSON list of hole names, in the same order as in training")
    ap.add_argument("--bins", type=int, default=2)
    ap.add_argument("--no-auto-stop", action="store_true")
    ap.add_argument("--min-s", type=float, default=6.0)
    args = ap.parse_args(own)

    holes = json.loads(args.holes)
    target = target_dict(args.hole, args.bin, holes, args.bins)
    stop = AutoStop(min_s=args.min_s, enabled=not args.no_auto_stop)
    install_patches(target, stop)
    print(f"[vla_runner] target: {args.hole} -> bin {args.bin}   numbers: "
          + " ".join(f"{int(v)}" for v in target.values()), flush=True)

    from lerobot.scripts.lerobot_rollout import main as rollout_main
    sys.argv = ["lerobot-rollout"] + rollout_args
    rollout_main()
    print(f"[vla_runner] finished ({'arm returned to start pose' if STATE['stopped_early'] else 'time limit'})",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
