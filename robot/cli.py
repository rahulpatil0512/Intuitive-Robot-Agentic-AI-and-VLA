"""All commands of `python main.py` (conda env robot_v2).

  RUN THE ROBOT
    python main.py                    the app window: loads everything, then talk or type (same as: app)
    python main.py app --sim          the app without arm and camera (a pretend table)
    python main.py voice              speak to the robot in the terminal      (add --sim: no hardware)
    python main.py chat               type to the robot in the terminal       (add --sim: no hardware)
    python main.py move --color red --bin 2       one pick-and-place, no voice

  SETUP
    python main.py check              test the whole setup
    python main.py setup-voice        download the female voice (one time)
    python main.py setup-scene        mark holes and bins in the camera picture (one time)
    python main.py look               show what the robot sees right now
    python main.py live               live camera window + detection + spoken scene changes (no arm)

  DATA AND TRAINING
    python main.py plan | record | status | mark-bad 12     the recording plan and the recordings
    python main.py make-target-dataset  add the target hole/bin numbers to the recording
    python main.py trim-dataset       idle time of the recordings + a trimmed copy (--analyse = numbers only)
    python main.py train --trimmed --gpu 1   train the VLA (--resume to continue, --dry-run to print)
    python main.py train --model act --trimmed --gpu 1   train another LeRobot policy (act, diffusion, ...)
    python main.py record-anywhere    PICK FROM ANYWHERE: record pickings of pills lying anywhere
    python main.py make-point-dataset ... + the hole recordings -> one dataset with point targets
    python main.py train --model act --dataset intuitive_pills_point --gpu 1   train the anywhere model
    python main.py models             every trained model: type, checkpoint, usable on the arm

  TESTS AND MEASUREMENTS (no arm unless it says so)
    python main.py check-labels       offline: does every episode's movement fit its target?
    python main.py check-model        offline: does the model follow the target?
    python main.py compare-models     offline: the model in use vs every checkpoint of the new training
    python main.py test-vla           ON THE ARM: all 8 hole/bin tests, accuracy table
    python main.py runtime-test       ON THE ARM (or --mock): several moves in a row, no reload
    python main.py eval-agent         the evaluation sentences against the real LLM (7 Dec planner)
    python main.py eval-reasoner      understanding v2: held-out reasoning sentences + the Phase 4 set
    python main.py hand-check         your hand in the camera picture (calibration; nothing moves)
    python main.py latency            reply times of ears, brain and mouth (pretend arm)
    python main.py gpu-report         GPU memory and speed of every model
    python main.py phase-check        offline: the arm-phase tracker on the recorded episodes
    python main.py make-mock-frames   camera pictures for runtime-test --mock
"""
from __future__ import annotations

import argparse
from pathlib import Path
import logging
import sys


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python main.py", description="Intuitive Robot", epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to another config.yaml")
    sub = ap.add_subparsers(dest="cmd")
    sim_help = "no arm and no camera: a pretend table. Optional colours per hole, e.g. red,blue,empty,black"
    sp = sub.add_parser("app", help="the app window (default)")
    sp.add_argument("--sim", nargs="?", const="red,blue,green,black", default=None, help=sim_help)
    sp.add_argument("--no-voice", action="store_true", help="the robot does not speak (text only)")
    sp.add_argument("--no-listen", action="store_true", help="no microphone (type only)")
    sp.add_argument("--no-window", action="store_true", help="do not open a window (open the address yourself)")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--start", action="store_true", help="start loading at once (no start screen)")
    sp.add_argument("--policy", default="", help="run this model (a pretrained_model folder) instead of vla.policy_path")
    for name in ("chat", "voice"):
        sp = sub.add_parser(name)
        sp.add_argument("--sim", nargs="?", const="red,blue,green,black", default=None, help=sim_help)
        sp.add_argument("--no-live", action="store_true", help="no live window")
        sp.add_argument("--policy", default="", help="run this model (a pretrained_model folder) instead of vla.policy_path")
    sp = sub.add_parser("move")
    sp.add_argument("--color", default=None)
    sp.add_argument("--bin", type=int, required=True)
    sp.add_argument("--hole", default=None, help='e.g. "top left". Empty = find it by camera')
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--policy", default="", help="run this model (a pretrained_model folder) instead of vla.policy_path")
    for name in ("check", "setup-voice", "status", "check-labels", "phase-check"):
        sub.add_parser(name)
    for name in ("setup-scene", "look"):
        sp = sub.add_parser(name)
        sp.add_argument("--image", default=None, help="use a saved picture instead of the camera")
        if name == "look":
            sp.add_argument("--no-vlm", action="store_true", help="OpenCV only")
        else:
            sp.add_argument("--points", default=None, help='type the positions instead of clicking: "x,y x,y ..."')
    sp = sub.add_parser("live", help="live camera window + detection + spoken scene changes (no arm)")
    sp.add_argument("--sim", nargs="?", const="red,,,blue", default=None, help="pretend table, e.g. red,,,blue")
    sp.add_argument("--quiet", action="store_true", help="print the scene changes instead of speaking")
    sp.add_argument("--no-window", action="store_true", help="no window (detection + speech only)")
    sp.add_argument("--wrist", action="store_true", help="also show the wrist camera")
    sub.add_parser("plan").add_argument("--force", action="store_true")
    sub.add_parser("record").add_argument("--count", type=int, default=0, help="stop after this many episodes")
    sub.add_parser("mark-bad").add_argument("episode", type=int)
    sp = sub.add_parser("make-target-dataset")
    sp.add_argument("--src", default="", help="recorded dataset folder (default from config.yaml)")
    sp = sub.add_parser("trim-dataset", help="idle time of the recordings + a trimmed copy (original unchanged)")
    sp.add_argument("--analyse", action="store_true", help="only measure, write nothing")
    sp.add_argument("--keep", type=float, default=None, help="seconds of rest kept before/after (config trim.keep_s)")
    sp = sub.add_parser("train")
    sp.add_argument("--resume", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--trimmed", action="store_true", help="train on the trimmed copy (trim-dataset)")
    sp.add_argument("--gpu", type=int, default=None, help="train on this GPU only (0 to 3, nvidia-smi numbers)")
    sp.add_argument("--model", default=None, help="which entry of training.policies (smolvla, act, diffusion, ...)")
    sp.add_argument("--dataset", default="", help="train on this dataset folder in datasets/ (e.g. a point dataset)")
    sp = sub.add_parser("record-anywhere", help="record pickings of pills lying anywhere (leader arm)")
    sp.add_argument("--count", type=int, default=40, help="how many episodes in total")
    sp = sub.add_parser("make-point-dataset", help="hole + anywhere recordings -> one dataset with point targets")
    sp.add_argument("--src", action="append", default=[], help="a recorded dataset folder (repeat for more)")
    sp.add_argument("--out", default="intuitive_pills_point", help="name of the new dataset in datasets/")
    sub.add_parser("models", help="every trained model on this PC")
    sp = sub.add_parser("check-model")
    sp.add_argument("--policy", default="", help="a pretrained_model folder (default: the model in use)")
    sp.add_argument("--episodes", type=int, default=16)
    sp.add_argument("--num-steps", type=int, default=0, help="flow-matching steps (0 = as trained, 10)")
    sp = sub.add_parser("compare-models", help="offline numbers of several models in one table")
    sp.add_argument("models", nargs="*", help="pretrained_model folders or training output folders")
    sp.add_argument("--episodes", type=int, default=16)
    sp.add_argument("--num-steps", type=int, default=5, help="flow-matching steps (5 = as the runtime)")
    sp = sub.add_parser("test-vla")
    sp.add_argument("--policy", default="", help="a pretrained_model folder (default: the model in use)")
    sp.add_argument("--hole", default="", help="test only this hole")
    sp = sub.add_parser("runtime-test", help="load once, several moves in a row")
    sp.add_argument("--mock", action="store_true", help="no arm: pretend motors + recorded pictures")
    sp.add_argument("--steps", default="", help='e.g. "top left:1, top right:2, bottom left:1"')
    sp.add_argument("--switch", default="", choices=["", "rest", "release"])
    sp.add_argument("--estop-after", type=float, default=0, help="test: emergency stop after N seconds")
    sp.add_argument("--policy", default="", help="a pretrained_model folder (default: the model in use)")
    sp.add_argument("--frozen", action="store_true", help="mock test: motors ignore commands (stall test)")
    sp.add_argument("--num-steps", type=int, default=0, help="flow-matching steps (0 = config / as trained)")
    sp.add_argument("--rtc-horizon", type=int, default=0, help="RTC execution_horizon (0 = config)")
    sp = sub.add_parser("make-mock-frames")
    sp.add_argument("--episode", type=int, default=0)
    sp.add_argument("--seconds", type=float, default=8)
    sp = sub.add_parser("eval-agent", help="the evaluation sentences against the real LLM (no arm)")
    sp.add_argument("--model", default="", help="another pulled Ollama model, e.g. qwen2.5:3b")
    sp = sub.add_parser("eval-reasoner", help="understanding v2 against the real LLM (no arm)")
    sp.add_argument("--model", default="", help="another pulled Ollama model, e.g. qwen2.5:7b-instruct")
    sp.add_argument("--set", default="both", choices=["both", "held-out", "phase4"])
    sp.add_argument("--no-check", action="store_true", help="without the second, independent reading")
    sp.add_argument("--only", default="", help="only cases whose id contains this text")
    sp = sub.add_parser("hand-check", help="hand / pointing detection on the live camera (nothing moves)")
    sp.add_argument("--seconds", type=float, default=30)
    sp.add_argument("--episodes", action="store_true", help="instead: false hands on the recorded episodes")
    sp = sub.add_parser("latency", help="reply times of the whole robot at the desk (pretend arm)")
    sp.add_argument("--play", action="store_true", help="also play the robot's voice")
    sp = sub.add_parser("gpu-report", help="measure GPU memory and speed of every model")
    sp.add_argument("--skip", default="", help="comma list of parts to skip: vla,llm,vlm,whisper,load")
    return ap


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    from robot.config import load_config
    from robot.gpu_plan import apply_process_env
    cfg = load_config(args.config)
    apply_process_env(cfg)               # each model on its GPU (config.yaml gpus) BEFORE PyTorch starts
    try:
        return _run(args, cfg)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 2


def _run(args, cfg) -> int:  # noqa: C901 - one plain dispatch
    cmd = args.cmd or "app"
    if cmd in ("app", "chat", "voice", "move") and getattr(args, "policy", ""):
        cfg["vla"]["policy_path"] = args.policy          # this session only; config.yaml is unchanged
    if cmd == "app":
        from robot.app.server import run_app
        a = args if args.cmd else argparse.Namespace(sim=None, no_voice=False, no_listen=False, no_window=False,
                                                     port=8765, start=False, policy="")
        return run_app(cfg, sim=a.sim, voice=not a.no_voice, listen=not a.no_listen,
                       open_window=not a.no_window, port=a.port, auto_start=a.start)
    if cmd in ("chat", "voice"):
        from robot.app.console import cmd_dialog
        return cmd_dialog(cfg, cmd == "voice", args.sim, not args.no_live)
    if cmd == "live":
        from robot.app.console import cmd_live
        return cmd_live(cfg, args.sim, args.quiet, not args.no_window, args.wrist)
    from robot.tools import commands as c
    if cmd == "move":
        return c.cmd_move(cfg, args.color.lower() if args.color else None, args.bin, args.hole, args.dry_run)
    if cmd == "check":
        return c.cmd_check(cfg)
    if cmd == "setup-voice":
        from robot.senses.speech import download_voice
        return 0 if download_voice(cfg) else 1
    if cmd == "setup-scene":
        return c.cmd_setup_scene(cfg, args.image, args.points)
    if cmd == "look":
        return c.cmd_look(cfg, args.image, args.no_vlm)
    if cmd == "plan":
        return c.cmd_plan(cfg, args.force)
    if cmd == "status":
        return c.cmd_status(cfg)
    if cmd == "record":
        return c.cmd_record(cfg, args.count)
    if cmd == "mark-bad":
        ok = c.PlanStore(cfg).mark_bad(args.episode)
        print("Marked bad." if ok else "No recorded episode with that number.")
        return 0 if ok else 1
    if cmd == "make-target-dataset":
        return c.cmd_make_target_dataset(cfg, args.src)
    if cmd == "trim-dataset":
        from robot.tools.trim_dataset import main_from_config as trim_dataset
        return trim_dataset(cfg, analyse_only=args.analyse, keep_s=args.keep)
    if cmd == "train":
        if args.model:
            known = list((cfg["training"].get("policies") or {}).keys())
            if args.model not in known:
                print(f"[ERROR] --model {args.model}: not in training.policies ({', '.join(known)})")
                return 2
            cfg["training"]["policy"] = args.model
        if args.dataset:
            from robot.config import resolve as _resolve
            root = _resolve(str((cfg.get("trim") or {}).get("dir", "datasets"))) / args.dataset
            if not (root / "meta" / "info.json").is_file():
                print(f"[ERROR] no dataset at {root}")
                return 2
            cfg["dataset"]["dir"], cfg["dataset"]["name"] = str(root.parent), args.dataset
        return c.cmd_train(cfg, args.resume, args.dry_run, trimmed=args.trimmed and not args.dataset, gpu=args.gpu)
    if cmd == "record-anywhere":
        from robot.tools.point_dataset import cmd_record_anywhere
        return cmd_record_anywhere(cfg, args.count)
    if cmd == "make-point-dataset":
        from robot.tools.point_dataset import make_point_dataset
        ds = cfg["dataset"]
        srcs = args.src or [str(Path(str((cfg.get("trim") or {}).get("dir", "datasets"))) /
                                str((cfg.get("trim") or {}).get("name") or ds["name"])),
                            str(Path(str(ds["dir"])) / f"{ds.get('recorded_name', 'intuitive_pills')}_anywhere")]
        srcs = [s for s in srcs if (Path(s) / "meta" / "info.json").is_file() or
                (Path(__file__).resolve().parents[1] / s / "meta" / "info.json").is_file()]
        if not srcs:
            print("[ERROR] no recorded dataset found. Record first:  python main.py record-anywhere")
            return 2
        return make_point_dataset(cfg, srcs, args.out)
    if cmd == "models":
        return c.cmd_models(cfg)
    if cmd == "check-labels":
        from robot.tools.check_labels import main_from_config as check_labels
        return check_labels(cfg)
    if cmd == "check-model":
        from robot.tools.check_model import main_from_config as check_model
        return check_model(cfg, args.policy, args.episodes, args.num_steps)
    if cmd == "compare-models":
        from robot.tools.check_model import compare_from_config
        return compare_from_config(cfg, args.models, args.episodes, args.num_steps)
    if cmd == "test-vla":
        return c.cmd_test_vla(cfg, args.policy, args.hole)
    if cmd == "runtime-test":
        if args.num_steps:
            rc = cfg.setdefault("runtime", {})
            rc["policy_overrides"] = {**(rc.get("policy_overrides") or {}), "num_steps": args.num_steps}
        if args.rtc_horizon:
            cfg.setdefault("runtime", {}).setdefault("rtc", {})["execution_horizon"] = args.rtc_horizon
        return c.cmd_runtime_test(cfg, args.mock, args.steps, args.switch, args.estop_after,
                                  args.policy or None, args.frozen)
    if cmd == "make-mock-frames":
        from robot.tools.mock_frames import make
        print("Saved:", make(cfg, args.episode, args.seconds))
        return 0
    if cmd == "phase-check":
        from robot.tools.phase_check import main_from_config as phase_check
        return phase_check(cfg)
    if cmd == "eval-agent":
        from robot.tools.eval_agent import main_from_config as eval_agent
        return eval_agent(cfg, args.model)
    if cmd == "eval-reasoner":
        from robot.tools.eval_reasoner import main_from_config as eval_reasoner
        return eval_reasoner(cfg, args.model, self_check=not args.no_check, only=args.only, sets=args.set)
    if cmd == "hand-check":
        from robot.senses.hands_watch import episode_check, live_check
        from robot.senses.perception import Eyes
        eyes = Eyes(cfg)
        if args.episodes:
            import glob
            from robot.config import resolve
            vids = sorted(glob.glob(str(resolve("datasets") / "*" / "videos" / "observation.images.camera1" / "*" / "*.mp4")))
            vids = [v for v in vids if "intuitive_pills_48" in v and "target" not in v] or vids
            r = episode_check(cfg, eyes, vids, every=10)
            print(f"{r['frames']} pictures of recorded episodes (no hands in them): {r['hand_frames']} with a "
                  f"'hand' ({r['rate_pct']} %), {r['in_holder_frames']} of them over the holder.")
            return 0
        return live_check(cfg, eyes, args.seconds)
    if cmd == "latency":
        from robot.app.assemble import WHISPER_HINT, Warmup, build_agent
        from robot.tools.latency_report import main_from_config as latency
        return latency(cfg, build_agent, Warmup, WHISPER_HINT, play=args.play)
    if cmd == "gpu-report":
        from robot.tools.gpu_report import main_from_config as gpu_report
        return gpu_report(cfg, [s.strip() for s in args.skip.split(",") if s.strip()])
    _parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
