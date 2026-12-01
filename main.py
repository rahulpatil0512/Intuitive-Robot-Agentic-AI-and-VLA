"""Intuitive Robot - talk to a robot arm that sorts pills by colour.

  SETUP
    python main.py check              test the whole setup
    python main.py setup-voice        download the female voice (one time)
    python main.py setup-scene        mark holes and bins in the camera picture (one time)
    python main.py look               show what the robot sees right now
    python main.py live               live camera window + detection + spoken scene changes (no arm)

  DATA AND TRAINING
    python main.py plan               create and show the recording plan
    python main.py record             record the next episodes of the plan
    python main.py status             recording progress
    python main.py mark-bad 12        do not train on dataset episode 12 (it is re-recorded)
    python main.py make-target-dataset  add the target hole/bin numbers to the recording
    python main.py train              train the VLA   (--resume to continue, --dry-run to print)
    python main.py check-labels       offline: does every episode's movement fit its target?
    python main.py check-model        offline: does the model follow the target? (no robot)
    python main.py compare-models     Phase 5: old model vs every checkpoint of the new training, one table
    python main.py test-vla           run all 8 hole/bin tests and write the accuracy table

  USE
    python main.py move --color red --bin 2     one pick-and-place, no voice
    python main.py chat               type to the robot      (add --sim to test without robot)
    python main.py voice              speak to the robot     (add --sim to test without robot)
                                      (v2 and --sim: with the live window; --no-live = without)

  V2 RUNTIME (conda env robot_v2, LeRobot 0.7: model loaded ONCE, no reload between pills)
    python main.py runtime-test --mock          whole runtime at the desk, no arm
    python main.py runtime-test --steps "top left:1, top right:2, bottom left:1"   on the arm
    python main.py phase-check        offline: phase tracker on the recorded episodes
    python main.py gpu-report         measure GPU memory and speed of every model
    python main.py make-mock-frames   camera pictures for --mock (from a recording)

  PHASE 5 (retraining without the learned wait; nothing here moves the arm or starts a training)
    python main.py trim-dataset       idle time of the recordings + a trimmed copy (--analyse = numbers only)
    python main.py train --trimmed --gpu 0 --dry-run   the training command for the trimmed copy

  PHASE 4 (talking while the arm works; no arm moves in these two)
    python main.py eval-agent         the evaluation sentences against the real LLM (--model to compare)
    python main.py latency            reply times of ears, brain and mouth (pretend arm; --play = audible)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.config import load_config, resolve  # noqa: E402
from robot.lerobot_cli import Arm, LeRobot, run, show, unknown_flags  # noqa: E402
from robot.llm import Ollama  # noqa: E402
from robot.plan import PlanStore, balance_report, scene_text  # noqa: E402

SAFETY = ("Before the arm moves: table clear, bins empty, arm in its rest pose, "
          "one hand near the power switch.")


def ask_arm_moves(what: str = "") -> bool:
    """The rule: before the arm moves, ask and wait for a yes."""
    print("\n" + SAFETY)
    if what:
        print(what)
    return input("Ready? Arm will move. Type y and ENTER: ").strip().lower() in ("y", "yes")


def persistent(cfg) -> bool:
    from robot.runtime import use_persistent
    try:
        return use_persistent(cfg)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        raise


def config_mock(cfg) -> bool:
    return bool((cfg.get("runtime") or {}).get("mock", False))


def make_runtime(cfg, mock=None, policy=None, quiet=False):
    """Load the v2 runtime once: policy + arm (or mock) + warm-up. Prints what takes how long.

    mock=None: as in config.yaml (runtime.mock). (Before Phase 3 the default was False, which
    silently ignored runtime.mock: true and connected the REAL arm.)
    """
    mock = config_mock(cfg) if mock is None else bool(mock)
    from robot.gpu_plan import plan
    from robot.runtime import VLARuntime

    def on_event(kind, d):
        if quiet:
            return
        if kind == "phase":
            print(f"   [arm] step {d['step']}: {d['phase']:<8} after {d['t']:5.1f} s   gripper {d['gripper']}")
        elif kind == "move_started":
            print(f"   [arm] step {d['step']} of {d['of']}: {d['hole']} -> bin {d['bin']}"
                  + ("   (switching while moving)" if d.get("continuing") else ""))
        elif kind == "move_done":
            print(f"   [arm] step {d['step']}: {d['outcome']} in {d['seconds']} s"
                  f"   pill in gripper: {d['pill_held']}   restarts: {d['restarts']}")
        elif kind in ("restart", "stalled", "stuck", "timeout", "watchdog", "estop", "home", "finish_home",
                      "recover"):
            print(f"   [arm] {kind.upper()}: { {k: v for k, v in d.items() if k != 'time'} }")

    dev = plan(cfg)["devices"]["vla"] if cfg.get("gpus") else "cuda"
    rt = VLARuntime(cfg, mock=mock, policy_path=policy, on_event=on_event, device=dev,
                    log_dir=resolve("logs"))
    print(f"Loading the VLA once ({'MOCK arm, no hardware' if mock else 'real arm'}, device {dev}) ...")
    t = rt.load()
    print(f"  loaded in {t['total_load_s']} s  (policy + connect {t['load_policy_and_connect_s']} s, "
          f"warm-up {t.get('warmup_s', 0)} s, inferences {t.get('warmup_inferences_ms')} ms)")
    if t.get("vla_gpu"):
        print(f"  VLA GPU: {t['vla_gpu']}, {t.get('vla_gpu_mem_mib')} MiB for the model")
    return rt


def parse_steps(text: str, cfg):
    """'top left:1, bottom right:2' -> [('top left', 1), ('bottom right', 2)]"""
    holes = [h.lower() for h in cfg["scene"]["holes"]]
    out = []
    for part in (text or "").split(","):
        if not part.strip():
            continue
        hole, _, b = part.rpartition(":")
        hole = hole.strip().lower()
        if hole not in holes or not b.strip().isdigit():
            raise ValueError(f"Bad step '{part.strip()}'. Use e.g. \"top left:1\". Holes: {holes}")
        out.append((hole, int(b)))
    return out


def make_models(cfg):
    if cfg.get("_v2") and cfg.get("gpus") and (cfg["gpus"] or {}).get("manage_ollama", True):
        # v2: each model on the Ollama server of its GPU (config.yaml gpus)
        from robot.gpu_plan import model_url
        return Ollama(cfg["llm"], base_url=model_url(cfg, "llm")), Ollama(cfg["vlm"], base_url=model_url(cfg, "vlm"))
    llm = Ollama(cfg["llm"])
    vlm = Ollama(cfg["vlm"], base_url=cfg["llm"].get("base_url"))
    return llm, vlm


def overhead_frame(cfg, runtime):
    """The newest overhead picture from the robot's own camera (BGR for OpenCV)."""
    import cv2
    name = str(cfg["cameras"].get("overhead_name", "camera1"))
    return lambda: cv2.cvtColor(runtime.robot.latest_frame(name), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------ setup ---
def cmd_check(cfg) -> int:
    print("\n--- Intuitive Robot: setup check ---")
    lr = LeRobot(cfg)
    fake_policy = resolve("outputs") / "x"
    for label, cmd in (("lerobot-record ", lr.record_cmd("test", resume=False)),
                       ("lerobot-train  ", lr.train_cmd()),
                       ("lerobot-rollout", [str(cfg["lerobot"].get("rollout_executable", "lerobot-rollout"))]
                        + lr.rollout_args("test", lr.find_policy() or fake_policy))):
        unknown = unknown_flags(cmd)
        if unknown is None:
            print(f"  [FAIL] {label}: could not be started. Run 'conda activate robot_v2' (v1: gpu) first, "
                  "or put the full path in config.yaml.")
        elif unknown:
            print(f"  [WARN] {label}: not found in its --help: {unknown}")
            print(f"         Can be a false alarm. If the real command fails, send me the output "
                  f"of '{cmd[0]} --help'.")
        else:
            print(f"  [ OK ] {label}: found, all options known")
    if cfg.get("_v2"):
        from robot.gpu_plan import gpu_memory, plan
        from robot.runtime import import_plugin, lerobot_version, persistent_available
        ok = persistent_available()
        print(f"  [{' OK ' if ok else 'FAIL'}] Runtime: persistent, LeRobot "
              f"{'.'.join(map(str, lerobot_version()))} (model loaded once)")
        try:
            plug = import_plugin()
            print(f"  [ OK ] Robot plugin so101_target ({plug.__file__})")
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] Robot plugin so101_target: {exc}")
        p = plan(cfg)
        print(f"  [ OK ] GPU plan: VLA GPU {p['gpus']['vla']}, Whisper GPU {p['gpus']['whisper']}, "
              f"LLM GPU {p['gpus']['llm']} ({p['ollama_urls']['llm']}), "
              f"VLM GPU {p['gpus']['vlm']} ({p['ollama_urls']['vlm']})")
        for gm in gpu_memory():
            print(f"         GPU {gm['index']}: {gm['used_mib']} / {gm['total_mib']} MiB used now")
    else:
        print("  [ OK ] Runtime: v1 (one lerobot-rollout process per pick)")
    llm = Ollama(cfg["llm"])                       # pulled models are shared by all Ollama servers
    vlm = Ollama(cfg["vlm"], base_url=cfg["llm"].get("base_url"))
    for label, model in (("LLM (understands you)", llm), ("VLM (looks at the table)", vlm)):
        st = model.status()
        print(f"  [{' OK ' if st == 'ok' else 'WARN'}] {label} {model.model}: {st}")
    try:
        import cv2
        print(f"  [ OK ] OpenCV {cv2.__version__}")
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] OpenCV missing ({exc}). It comes with LeRobot - use the same conda env.")
    try:
        import cv2
        gui = "OpenCV" if "GUI" in cv2.getBuildInformation() and "NONE" not in \
            cv2.getBuildInformation().split("GUI:")[-1].split("\n")[0] else ""
        if not gui:
            import tkinter  # noqa: F401
            gui = "Tk (this OpenCV has no windows)"
        print(f"  [ OK ] Live window: {gui}")
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] Live window not possible ({exc}); detection and speech still work")
    from robot.perception import Eyes
    eyes = Eyes(cfg)
    print(f"  [{' OK ' if eyes.ready else 'TODO'}] Scene setup (holes and bins): "
          + ("done" if eyes.ready else "run  python main.py setup-scene"))
    try:
        import langgraph  # noqa: F401
        print("  [ OK ] LangGraph installed")
    except Exception:  # noqa: BLE001
        print("  [WARN] LangGraph not installed - the agent runs the same steps without it")
    # Phase 4: listening, planner, evaluation set
    listen = cfg.get("listen") or {}
    mode = str(listen.get("mode", "always"))
    print(f"  [ OK ] Listening: {mode}" + (f" (wake words: {', '.join(listen.get('wake_words') or [])})"
                                           if mode == "wake_word" else " (the LLM ignores talk to others)")
          + f", barge-in {'on' if listen.get('barge_in', True) else 'off'}, "
          f"sentence ends after {listen.get('silence_s', 0.7)} s of quiet")
    whisper_gpu = (cfg.get("gpus") or {}).get("whisper") if cfg.get("_v2") else None
    print(f"  [ OK ] Whisper {cfg['stt'].get('model_size', 'medium')}: own process"
          + (f", GPU {whisper_gpu}" if whisper_gpu is not None else ""))
    print("  [ OK ] Planner: the LLM plans, fixed code checks every plan (robot/planner.py); "
          "rule reader if Ollama is down")
    try:
        import json as _json
        n_eval = len(_json.loads(resolve("data/eval_sentences.json").read_text(encoding="utf-8"))["cases"])
        print(f"  [ OK ] Evaluation sentences: {n_eval} (python main.py eval-agent)")
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] Evaluation sentences not readable ({exc})")
    try:
        import sounddevice as sd
        n_in = sum(1 for d in sd.query_devices() if d["max_input_channels"] > 0)
        print(f"  [{' OK ' if n_in else 'WARN'}] Microphones found: {n_in}")
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] sounddevice not usable ({exc}) - only 'chat' will work")
    try:
        import faster_whisper  # noqa: F401
        print("  [ OK ] faster-whisper installed")
    except Exception:  # noqa: BLE001
        print("  [WARN] faster-whisper not installed - only 'chat' will work")
    from robot.speech import Voice
    engine = Voice(cfg).load()
    print(f"  [{' OK ' if engine == 'kokoro' else 'WARN'}] Voice: {engine}"
          + ("" if engine == "kokoro" else "   (for the nice female voice: python main.py setup-voice)"))
    store = PlanStore(cfg)
    if store.exists():
        print(f"  [ OK ] Recording: {len(store.done_ids())} of {len(store.load())} episodes done, "
              f"{lr.total_episodes()} in the dataset")
    else:
        print("  [TODO] Recording plan: run  python main.py plan")
    policy = lr.find_policy()
    print(f"  [{' OK ' if policy else 'TODO'}] Trained model: {policy or 'none yet (python main.py train)'}")
    import copy as _copy
    tcfg = _copy.deepcopy(cfg)
    err = use_trimmed_dataset(tcfg)
    print(f"  [{' OK ' if not err else 'TODO'}] Phase 5 trimmed dataset: "
          + (str(Path(tcfg['dataset']['dir']) / tcfg['dataset']['name']) if not err else err) + "\n")
    return 0


def cmd_setup_scene(cfg, image, points=None) -> int:
    from robot.perception import setup_scene
    print("\nThe pill holder must be EMPTY now, and the arm must not cover it.")
    print("A window opens. Click what the green text asks for:")
    print("  1. the centre of each hole   2. two opposite corners of each bin\n")
    input("Press ENTER when the holder is empty... ")
    pts = None
    if points:
        pts = [tuple(int(v) for v in pair.split(",")) for pair in points.split()]
    eyes = setup_scene(cfg, image, pts)
    print(f"Saved: {eyes.map.path}")
    print(f"Open this picture and check that circles and boxes sit right:\n  {eyes.out_dir / 'scene_check.png'}")
    return 0


def cmd_look(cfg, image, no_vlm) -> int:
    from robot.perception import Eyes
    _, vlm = make_models(cfg)
    eyes = Eyes(cfg, None if no_vlm else vlm)
    scene = eyes.look(use_vlm=not no_vlm, source=image)
    print(f"\n  {'hole':<14}{'result':<12}{'OpenCV':<10}{'VLM':<10}{'difference to empty'}")
    for h in scene.holes:
        result = (h.color or "?") + (" (unsure)" if h.uncertain else "") if h.occupied else "empty"
        print(f"  {h.name:<14}{result:<12}{str(h.cv_color or '-'):<10}"
              f"{str(h.vlm_color or '-'):<10}{h.diff:.1f}")
    print(f"\n  VLM used: {'yes' if scene.used_vlm else 'no'}")
    print(f"  Robot would say: {scene.describe()}")
    print(f"  Picture with the result: {eyes.out_dir / 'last_look.png'}\n")
    return 0


# --------------------------------------------------------- data + training ---
def cmd_plan(cfg, force) -> int:
    store = PlanStore(cfg)
    if store.exists() and not force:
        plan = store.load()
        print(f"\nPlan already exists: {store.plan_file}   (--force makes a new one)")
    else:
        if store.exists() and store.done_ids():
            from robot.plan import make_plan
            old, new = store.load(), make_plan(cfg)
            same_start = len(new) >= len(old) and all(
                o["prompt"] == n["prompt"] and o["layout"] == __import__("json").loads(n["layout"])
                for o, n in zip(old, new))
            if not same_start:
                print("You already recorded episodes with the old plan, and the new plan would "
                      "change them.\nOnly raise dataset.episodes (keep seed, colours and prompt).")
                return 1
            print(f"Plan extended from {len(old)} to {len(new)} episodes. Recorded ones stay valid.")
        plan = store.create()
        print(f"\nPlan written: {store.plan_file}")
    print(balance_report(plan))
    prev = None
    for row in plan[:8]:
        print(f"\nEpisode {row['id']}")
        print(scene_text(row, prev))
        prev = row
    print("\n... (open the CSV file to see all episodes)\n")
    return 0


def cmd_status(cfg) -> int:
    store, lr = PlanStore(cfg), LeRobot(cfg)
    if not store.exists():
        print("No plan yet. Run:  python main.py plan")
        return 1
    plan = store.load()
    print(f"\n  planned episodes       : {len(plan)}")
    print(f"  recorded and good      : {len(store.done_ids())}")
    print(f"  marked bad             : {store.bad_episodes() or 'none'}")
    print(f"  episodes in the dataset: {lr.total_episodes()}   ({lr.root})")
    print(f"  trained model          : {lr.find_policy() or 'none yet'}\n")
    return 0


def cmd_record(cfg, count) -> int:
    store, lr = PlanStore(cfg), LeRobot(cfg)
    if not store.exists():
        store.create()
        print(f"Plan created: {store.plan_file}")
    plan, todo = store.load(), store.todo()
    if not todo:
        print("Every planned episode is recorded. Next:  python main.py train")
        return 0
    print(f"\n{len(todo)} episodes to record. Keys while recording:")
    print("  RIGHT ARROW = finish this episode     LEFT ARROW = record it again     ESC = stop")
    by_id = {r["id"]: r for r in plan}
    done = 0
    for row in todo:
        if count and done >= count:
            break
        prev = by_id.get(row["id"] - 1)
        print(f"\n================ Episode {row['id']} of {len(plan)} ================")
        print(scene_text(row, prev if prev and prev["id"] in store.done_ids() else None))
        answer = input("ENTER = record   s = skip for now   q = quit : ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        if lr.record(row["prompt"]):
            store.add_take(row["id"], lr.total_episodes() - 1)
            done += 1
            print(f"Saved as dataset episode {lr.total_episodes() - 1}.")
            if input("Was it a clean take? ENTER = yes   b = bad, record it again later : "
                     ).strip().lower() == "b":
                store.mark_bad(lr.total_episodes() - 1)
                print("Marked bad. It is not used for training and comes back at the end.")
        else:
            print("No episode was saved (stopped or error). You can try it again.")
            if input("ENTER = continue   q = quit : ").strip().lower() == "q":
                break
    return cmd_status(cfg)


def use_trimmed_dataset(cfg) -> str:
    """Phase 5: point the dataset settings at the trimmed copy (python main.py trim-dataset).
    Returns "" or an error. The copy keeps every episode in the same order, so the episode
    numbers of training.exclude_episodes still mean the same takes; checked here."""
    import json as _json
    ds, t = cfg["dataset"], cfg.get("trim") or {}
    src = Path(str(ds["dir"])) / str(ds["name"])
    name = str(t.get("name") or f"{ds['name']}_trim")
    root = resolve(str(t.get("dir", "datasets"))) / name
    try:
        n_src = _json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))["total_episodes"]
        n_dst = _json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))["total_episodes"]
    except FileNotFoundError as exc:
        return f"not found: {exc.filename}. Make it first:  python main.py trim-dataset"
    if n_src != n_dst:
        return (f"the trimmed copy has {n_dst} episodes, the original {n_src}: the episode numbers of "
                "training.exclude_episodes would point at other takes. Tell me before training.")
    ds["dir"], ds["name"] = str(root.parent), name
    return ""


def cmd_train(cfg, resume, dry, trimmed=False, gpu=None) -> int:
    import os as _os
    if trimmed:
        err = use_trimmed_dataset(cfg)
        if err:
            print(f"[ERROR] trimmed dataset: {err}")
            return 1
    if gpu is not None:
        # one training per GPU (multi-GPU training of ONE model does not work on Windows here:
        # no NCCL, and gloo crashes on GPU tensors - measured 26 Nov, PHASE5_REPORT.md)
        _os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        _os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"Training on GPU {gpu} only (CUDA_VISIBLE_DEVICES={gpu}).")
    store, lr = PlanStore(cfg), LeRobot(cfg)
    bad = store.bad_episodes() if store.exists() else []
    episodes = store.good_episodes() if bad else None
    skip = sorted(int(e) for e in (cfg["training"].get("exclude_episodes") or []))
    if skip:
        total = lr.total_episodes()
        if total == 0:
            print("[ERROR] Dataset not found or empty:", lr.root)
            return 1
        keep = [e for e in (episodes if episodes is not None else range(total)) if e not in skip]
        print(f"Leaving out episodes {skip}: training on {len(keep)} of {total} episodes.")
        episodes = keep
    cmd = lr.train_cmd(resume=resume, episodes=episodes)
    print("\n" + show(cmd) + "\n")
    if dry:
        return 0
    if lr.total_episodes() == 0:
        print("[ERROR] The dataset is empty. Record first:  python main.py record")
        return 1
    if not resume and lr.out_dir.exists():
        print(f"[ERROR] {lr.out_dir} already exists.\n"
              "  Continue that training:  python main.py train --resume\n"
              "  Or start again: rename or delete that folder first.")
        return 1
    print(f"Training on {len(episodes) if episodes else lr.total_episodes()} episodes. "
          "This takes hours. Ctrl+C stops it; --resume continues later.")
    if cfg.get("_v2") and sys.platform == "win32" and Path(cmd[0]).stem.lower() == "lerobot-train":
        # LeRobot 0.7 makes checkpoints/last a symlink: Windows refused it after checkpoint 005000
        # (WinError 1314, 27 Nov). The launcher runs the same lerobot-train with a junction instead.
        print("(started through robot/train_launcher.py: the same lerobot-train, with a Windows-safe "
              "checkpoints\\last link)")
        cmd = [sys.executable, "-m", "robot.train_launcher"] + cmd[1:]
    return run(cmd)


# -------------------------------------------------------------------- use ---
def attach_live(cfg, agent, eyes, frames, busy, status, ears=None):
    """Phase 3: continuous detection + spoken scene changes + live window. Returns closers."""
    from robot.live import Announcer, LivePerception, LiveView, live_cfg
    from robot.mouth import LOW, Mouth
    lc = live_cfg(cfg)
    closers = []
    live = LivePerception(eyes, frames, cfg, busy=busy).start()
    closers.append(live.stop)
    eyes.live = live                       # the agent now always uses the live scene

    def can_speak() -> bool:               # never while busy, moving or while you talk
        talking = isinstance(agent.voice, Mouth) and agent.voice.busy()
        return (not agent.busy and not busy() and not talking
                and not (ears is not None and getattr(ears(), "active", False)))

    mouth = isinstance(agent.voice, Mouth)

    def said(text: str) -> None:
        agent.last_said = text
        if getattr(agent, "typing", False) and not mouth:
            print()                        # do not write over the half-typed "you  >" line

    def reprompt(text: str) -> None:
        if getattr(agent, "typing", False) and not mouth:
            print("you  > ", end="", flush=True)   # what you typed so far is still kept

    # Phase 4: announcements go through the mouth with LOW priority (answers come first)
    voice = agent.voice.channel(LOW) if mouth else agent.voice
    ann = Announcer(cfg, live, voice, can_speak=can_speak, on_said=said,
                    log_event=agent.log_event, after_said=reprompt)
    closers.insert(0, ann.start().stop)
    if lc["window"]:
        view = LiveView(cfg, frames, eyes, live, status=status,
                        chat=lambda: (agent.last_heard, agent.last_said)).start()
        closers.insert(0, view.stop)
    print(f"Live eyes: detection {lc['detect_hz']} Hz, a hole changes after {lc['stable_frames']} equal "
          f"frames; window {'on (w = wrist camera, q = close window)' if lc['window'] else 'off'}; "
          f"spoken scene changes {'on' if lc['announce'] else 'off'}.")
    return closers


class Warmup:
    """Phase 4: load everything at the start, in parallel, and say how long each part took.
    Nothing is loaded later: Ollama keeps its models (keep_alive -1), Whisper has its process."""

    def __init__(self) -> None:
        self.threads = []
        self.times = {}
        self.errors = {}

    def run(self, name, fn) -> None:
        import threading
        import time as _t

        def go() -> None:
            t0 = _t.monotonic()
            try:
                fn()
                self.times[name] = round(_t.monotonic() - t0, 1)
            except Exception as exc:  # noqa: BLE001
                self.errors[name] = f"{type(exc).__name__}: {exc}"
        t = threading.Thread(target=go, name=f"warm-{name}", daemon=True)
        t.start()
        self.threads.append(t)

    def join(self, timeout: float = 240.0) -> None:
        import time as _t
        end = _t.monotonic() + timeout
        for t in self.threads:
            t.join(max(0.0, end - _t.monotonic()))
        self.threads = [t for t in self.threads if t.is_alive()]

    def report(self) -> str:
        parts = [f"{k} {v} s" for k, v in self.times.items()]
        parts += [f"{k} FAILED ({v})" for k, v in self.errors.items()]
        parts += [f"{t.name[5:]} still loading" for t in self.threads]
        return "Loaded: " + (", ".join(parts) or "nothing to load")


def warm_models(cfg, llm, vlm, warm: "Warmup") -> None:
    """Load the LLM (with the planner's fixed instructions, so Ollama keeps them in its prompt
    cache) and the VLM into their GPUs now. First VLM answer cold: 36 s."""
    from robot.planner import View, system_prompt, user_message
    holes = [h.lower() for h in cfg["scene"]["holes"]]
    n_bins = int(cfg["scene"]["bins"])
    if getattr(llm, "enabled", False):
        view = View(holes=holes, n_bins=n_bins, table={h: {"occupied": False} for h in holes})
        warm.run("LLM", lambda: llm.chat_json(system_prompt(holes, n_bins), user_message(view, "hello")))
    if getattr(vlm, "enabled", False):
        def vlm_warm() -> None:
            import cv2
            import numpy as np
            png = cv2.imencode(".png", np.full((64, 64, 3), 200, np.uint8))[1].tobytes()
            vlm.chat_json("Reply {}", "Reply {}", [png])
        warm.run("VLM", vlm_warm)


def sim_command(table, text: str, holes) -> str:
    """chat --sim only: change the pretend table, e.g. '!put red top left', '!take top left'."""
    words = text[1:].strip().lower().split()
    if not words:
        return "Commands: !put <colour> <hole>   !take <hole>   !table"
    hole = " ".join(words[2:] if words[0] == "put" else words[1:])
    if words[0] == "put" and len(words) >= 3 and hole in holes:
        table.put(words[1], hole)
        return f"(pretend table: {words[1]} pill put into the {hole} hole)"
    if words[0] == "take" and hole in holes:
        table.take(hole)
        return f"(pretend table: the {hole} hole is empty now)"
    if words[0] == "table":
        return f"(pretend table: {table.layout}, bins {table.bins})"
    return "Commands: !put <colour> <hole>   !take <hole>   !table"


def build_agent(cfg, voice, sim, ears=None, live_on=True, sync=True, warm=None):
    """ears: a function returning the ears (they are made after the agent), or None.
    warm: a Warmup; the LLM/VLM load in it while the VLA loads (join it before the greeting)."""
    from robot.agent import Agent, SimArm, SimEyes
    from robot.live import live_cfg
    closers = []
    live_on = bool(live_on and live_cfg(cfg)["enabled"])
    live_parts = None                      # (eyes, frames, busy, status) for attach_live
    sim_table = None
    warm = warm if warm is not None else Warmup()
    if cfg.get("_v2"):                     # also in --sim: the desk test uses the same LLM/VLM
        from robot.gpu_plan import OllamaServers
        servers = OllamaServers(cfg)
        print("Ollama servers per GPU:", servers.start())
        closers.append(servers.stop)
    llm, vlm = make_models(cfg)
    for label, model in (("LLM", llm), ("VLM", vlm)):
        st = model.status()
        if st != "ok":
            print(f"NOTE: {label} {st}. The robot still works with its fixed rules"
                  + (" and OpenCV." if label == "VLM" else "."))
            model.enabled = False
    warm_models(cfg, llm, vlm, warm)       # in the background, while the VLA loads
    stop_holder = {}
    if sim is not None:
        colors = [c.strip() for c in sim.split(",")]
        holes = list(cfg["scene"]["holes"])
        layout = {h: (colors[i] if i < len(colors) and colors[i] not in ("empty", "-") else "")
                  for i, h in enumerate(holes)}
        if live_on:
            # the pretend table is DRAWN as a camera picture, so the real detection code runs
            from robot.live import SimTable
            from robot.perception import Eyes
            table = sim_table = SimTable(holes, layout)
            eyes = Eyes(cfg, vlm, frame_source=table.render, scene_map=table.scene_map(cfg),
                        reference=table.reference())
            arm = SimArm(table, move_s=float(live_cfg(cfg)["sim_move_s"]))
            live_parts = (eyes, table, arm.busy, arm.status)
            print(f"SIMULATION - no camera, no arm. Pretend table: {layout}\n"
                  "  Change it while you chat:  !put red top left   !take top left   !table")
        else:
            eyes = SimEyes(layout)
            arm = SimArm(eyes)
            print(f"SIMULATION - no camera, no arm. Pretend table: {layout}")
    elif cfg.get("_v2") and persistent(cfg):
        # v2: load the VLA ONCE now (before the greeting); the robot owns the cameras.
        from robot.estop import KeyStop
        from robot.perception import Eyes
        from robot.runtime import PersistentArm
        if config_mock(cfg):
            print("MOCK ARM (config.yaml runtime.mock: true): no motors are used.")
        elif not ask_arm_moves("The arm moves only when you ask the robot to move a pill."):
            raise RuntimeError("Not started: the arm needs your OK.")
        rt = make_runtime(cfg)
        closers.insert(0, rt.close)
        eyes = Eyes(cfg, vlm, frame_source=overhead_frame(cfg, rt))
        if not eyes.ready:
            raise FileNotFoundError("Scene not set up. Run:  python main.py setup-scene")
        arm = PersistentArm(cfg, rt)
        if live_on:
            from robot.live import RobotFrames
            live_parts = (eyes, RobotFrames(cfg, rt),
                          lambda: rt.state.get("state") in ("moving", "estop", "needs_home"), rt.status)
        key = str((cfg.get("runtime") or {}).get("estop_key", "esc"))

        def on_key(reason: str) -> None:
            # Phase 4: through the hands, so the waiting steps are dropped too (and it is logged)
            fn = stop_holder.get("stop")
            if fn is not None:
                fn(reason)
            else:
                rt.estop(reason)
        ks = KeyStop(key, on_key)
        why = ks.start()
        closers.insert(0, ks.stop)
        print(f"Emergency stop: {key.upper()}" + (f" (NOT available: {why})" if why else "")
              + ". The power switch always works.")
    else:
        from robot.perception import Eyes
        eyes = Eyes(cfg, vlm)
        if not eyes.ready:
            raise FileNotFoundError("Scene not set up. Run:  python main.py setup-scene")

        def free_gpu() -> None:
            if cfg["vla"].get("free_gpu_before_move", True):
                llm.unload()
                vlm.unload()
        arm = Arm(cfg, before_move=free_gpu)
        if live_on:
            print("NOTE: the live window needs the v2 runtime (env robot_v2): here every pick is its own "
                  "LeRobot program that must open the cameras itself.")
    agent = Agent(cfg, eyes, arm, voice, llm, log_dir=resolve("logs"), sync=sync)
    closers.insert(0, agent.close)

    def stop_by_key(reason: str) -> None:
        from robot.mouth import say_safety
        was = agent.hands.busy()
        agent.hands.stop_now(reason)
        say_safety(agent.voice, "I stopped." if was else "I am not moving.")
    stop_holder["stop"] = stop_by_key
    if live_parts is not None:
        closers[:0] = attach_live(cfg, agent, *live_parts, ears=ears)
    agent.sim_table = sim_table
    agent.closers = closers
    agent.warmup = warm
    print(f"Agent engine: {agent.engine}   planner: {'LLM ' + llm.model if llm.enabled else 'rules (no LLM)'}")
    return agent


WHISPER_HINT = ("Pick the red pill and put it in bin 2. Blue pill, green pill, black pill, white pill, "
                "yellow pill. Bin 1, bin 2. Stop. Wait. Continue. Go home.")


def cmd_dialog(cfg, voice_mode, sim, live_on=True) -> int:
    """Phase 4: ears, brain, hands, eyes and mouth run at the same time (robot/session.py).
    Typing (chat) and speaking (voice) both feed the same session; the robot answers while
    the arm moves, and new tasks are queued."""
    import time as _t

    from robot.ears import ListeningEars, WhisperWorker
    from robot.language import parse
    from robot.mouth import Mouth
    from robot.session import Session
    from robot.speech import Silent, Voice
    warm = Warmup()
    voice = Voice(cfg) if voice_mode else Silent()
    if voice_mode:
        print(f"Voice engine: {voice.load()}")
        warm.run("voice", voice.warm)
    holder = {"agent": None, "ears": None}

    def on_start(t) -> None:
        agent = holder["agent"]
        if agent is None:
            return
        agent.last_said = t.text
        if agent.typing:
            print()                                    # do not write over the half-typed line
    def on_end(t) -> None:
        agent = holder["agent"]
        if agent is not None and t.meta.get("latency"):
            # end of your speech (or Enter) -> the robot's voice is really heard
            began = t.t_audio if t.t_audio is not None else t.t_start
            agent.log_event("latency", {"turn": t.meta.get("turn"),
                                        "reply_start_s": round(began - t.meta["t_heard"], 2),
                                        "voice_synth_s": round(began - t.t_start, 2)})
        if agent is not None and agent.typing:
            print("you  > ", end="", flush=True)         # what you typed so far is still kept

    mouth = Mouth(voice, on_start=on_start, on_end=on_end,
                  hold=lambda: bool(holder["ears"] is not None and holder["ears"].active)).start()
    whisper = None
    if voice_mode:
        whisper = WhisperWorker(cfg, hint=WHISPER_HINT)
        warm.run("Whisper (own process)", whisper.start)
    agent = None
    session = None
    try:
        agent = build_agent(cfg, mouth, sim, ears=lambda: holder["ears"], live_on=live_on, sync=False,
                            warm=warm)
        holder["agent"] = agent
        print("Loading the rest (LLM, VLM" + (", Whisper, voice" if voice_mode else "") + ") ...")
        warm.join()
        print(warm.report())
        session = Session(cfg, agent).start()
        print(SAFETY)
        print("Say or type 'stop' at any time: the arm stops at once. 'wait' / 'continue' pause and go on. "
              "'go home' after a stop. 'goodbye' ends.")
        agent.greet()
        if voice_mode:
            if whisper is None or whisper.device == "?":
                print("[ERROR] Whisper did not start:", warm.errors)
                return 1

            def heard(h) -> None:
                print(f"\nyou  > {h.text}" + ("   (you interrupted me)" if h.barge_in else ""))
                session.submit(h.text, "voice", h.t_end)
            ears = ListeningEars(cfg, whisper, heard, is_talking=mouth.is_talking, robot_said=mouth.recent,
                                 on_barge_in=mouth.interrupt, log_event=agent.log_event,
                                 on_false_barge_in=mouth.repeat_interrupted)
            holder["ears"] = ears.start()
            mode = str((cfg.get("listen") or {}).get("mode", "always"))
            print(f"\n[listening all the time ({mode}) - speak whenever you want. Ctrl+C ends]")
            while not session.done.wait(0.5):
                if ears.error:
                    print(f"[ERROR] microphone: {ears.error}")
                    return 1
            return 0
        while not session.done.is_set():
            agent.typing = True
            try:
                text = input("\nyou  > ").strip()
            except (KeyboardInterrupt, EOFError):
                print()
                return 0
            finally:
                agent.typing = False
            t_heard = _t.monotonic()
            if session.done.is_set():
                break
            if text.startswith("!") and getattr(agent, "sim_table", None) is not None:
                print(sim_command(agent.sim_table, text, list(cfg["scene"]["holes"])))
                continue
            session.submit(text, "keyboard", t_heard)
            if parse(text).bye:
                session.wait_idle(20)                  # let the goodbye be said, then end
        return 0
    except KeyboardInterrupt:
        print()
        return 0
    finally:
        if holder["ears"] is not None:
            holder["ears"].stop()
        if session is not None:
            session.close()
        if whisper is not None:
            whisper.stop()
        mouth.stop(wait_s=5)
        for close in getattr(agent, "closers", []) if agent is not None else []:
            try:
                close()
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] while closing: {exc}")


def cmd_live(cfg, sim, quiet, window, wrist) -> int:
    """Live window + continuous detection + spoken scene changes. No arm, no LLM.

    The cameras are opened ONCE here (one reader thread per camera). Do not run it at the
    same time as chat/voice/runtime-test: those own the cameras through the robot.
    """
    import time

    from robot.live import Announcer, CameraFrames, LivePerception, LiveView, SimTable, live_cfg
    from robot.perception import Eyes
    from robot.speech import Silent, Voice
    holes = list(cfg["scene"]["holes"])
    cfg.setdefault("live", {})
    cfg["live"] = {**(cfg.get("live") or {}), "wrist": bool(wrist or live_cfg(cfg)["wrist"])}
    table = None
    if sim is not None:
        colors = [c.strip() for c in sim.split(",")]
        table = SimTable(holes, {h: (colors[i] if i < len(colors) and colors[i] not in ("empty", "-") else "")
                                 for i, h in enumerate(holes)})
        frames = table
        eyes = Eyes(cfg, scene_map=table.scene_map(cfg), reference=table.reference())
    else:
        eyes = Eyes(cfg)
        if not eyes.ready:
            raise FileNotFoundError("Scene not set up. Run:  python main.py setup-scene")
        cam = cfg["cameras"]
        idx = {"overhead": int(cam.get("overhead_index", 0))}
        if cfg["live"]["wrist"]:
            idx["wrist"] = int(cam.get("wrist_index", 1))
        frames = CameraFrames(idx, int(cam.get("width", 640)), int(cam.get("height", 480))).start()
    voice = Silent() if quiet else Voice(cfg)
    print(f"Voice engine: {voice.load()}")
    live = LivePerception(eyes, frames, cfg).start()
    eyes.live = live
    live.add_listener(lambda ev: print(f"   [eyes] {ev.text()}"))
    last = {"said": ""}
    ann = Announcer(cfg, live, voice, on_said=lambda s: last.update(said=s)).start()
    view = None
    if window:
        view = LiveView(cfg, frames, eyes, live, chat=lambda: ("", last["said"])).start()
    try:
        time.sleep(1.5)
        for kind, err in getattr(frames, "errors", {}).items():
            print(f"[ERROR] {kind} camera: {err}")
        print("\n" + live.scene(timeout=5.0).describe())
        if table is not None:
            print("Change the pretend table:  !put red top left   !take top left   (ENTER alone = quit)")
            while True:
                text = input("table> ").strip()
                if not text:
                    break
                print(sim_command(table, text if text.startswith("!") else "!" + text, holes))
        else:
            print("Put pills in or take them out: the robot tells you what changed.\n"
                  "Close: q in the window, or Ctrl+C here.")
            while view is None or not view.closed.is_set():
                time.sleep(0.2)
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if view is not None:
            view.stop()
        ann.stop()
        live.stop()
        if hasattr(frames, "stop"):
            frames.stop()
    st = live.status()
    print(f"Detection ran at {st['fps']} Hz. Scene events: {len(live.events)}. Spoken: {len(ann.said)}."
          + (f" Window pictures shown: {view.shown}." if view is not None else "")
          + (f" Window error: {view.error}" if view is not None and view.error else ""))
    return 0


def cmd_move(cfg, color, bin_, hole, dry) -> int:
    lr = LeRobot(cfg)
    arm = Arm(cfg, lr)
    if hole is None and color is None:
        print("[ERROR] Give --color (the camera finds the pill) or --hole (no camera).")
        return 1
    if hole is None:
        from robot.perception import Eyes
        _, vlm = make_models(cfg)
        scene = Eyes(cfg, vlm).look()
        print(scene.describe())
        match = [h for h in scene.occupied() if h.color == color]
        if len(match) != 1:
            print(f"[ERROR] Found {len(match)} {color} pills. Use --hole \"top left\" to choose.")
            return 1
        hole = match[0].name
    prompt = arm.prompt(color, hole, bin_)
    print(f"Sentence for the VLA: {prompt}")
    if cfg.get("_v2") and not dry and persistent(cfg):
        if not ask_arm_moves(f"Move: {hole} hole -> bin {bin_}."):
            return 0
        rt = make_runtime(cfg)
        try:
            r = rt.move(hole, int(bin_))
            print(f"\nResult: {r.outcome} in {r.seconds} s (left rest after {r.first_motion_s} s), "
                  f"pill in gripper: {r.pill_held}")
            if rt.state.get("state") in ("estop", "needs_home") and \
                    input("ENTER = drive home slowly, n = leave it: ").strip().lower() != "n":
                rt.go_home()
        finally:
            rt.close()
        return 0
    policy = (lr.find_policy() or resolve("outputs") / "NO_MODEL_YET") if dry else None
    cmd = lr.rollout_cmd(prompt, policy, hole=hole, bin_=bin_)
    print("\n" + show(cmd) + "\n")
    if dry:
        return 0
    print(SAFETY)
    input("Press ENTER to move the arm... ")
    return run(cmd)


def cmd_runtime_test(cfg, mock, steps_text, switch, estop_after, policy, frozen) -> int:
    """Phase 2 test: load ONCE, then several pick-and-places in a row, no reload."""
    import json
    import threading
    import time as _time
    if not persistent(cfg):
        print("[ERROR] This needs LeRobot 0.7 (conda activate robot_v2).")
        return 1
    steps = parse_steps(steps_text or "top left:1, top right:2, bottom left:1", cfg)
    switch = switch or str((cfg.get("runtime") or {}).get("switch_point", "rest"))
    if frozen:
        cfg.setdefault("runtime", {})["mock_frozen"] = True
    ns = ((cfg.get("runtime") or {}).get("policy_overrides") or {}).get("num_steps")
    print(f"\nPlan: {len(steps)} pick-and-places, switch point '{switch}', "
          f"flow steps: {ns or 'as trained (10)'}"
          f"{' (config.yaml runtime.policy_overrides)' if ns else ''}, RTC horizon: "
          f"{((cfg.get('runtime') or {}).get('rtc') or {}).get('execution_horizon', 30)}:")
    for n, (h, b) in enumerate(steps, 1):
        print(f"  {n}. {h} hole -> bin {b}")
    mock = bool(mock or config_mock(cfg))
    if not mock and not ask_arm_moves("Put a pill in each of these holes. Bins empty."):
        print("Stopped. The arm did not move.")
        return 0
    rt = make_runtime(cfg, mock=mock, policy=policy)
    from robot.estop import KeyStop
    key = str((cfg.get("runtime") or {}).get("estop_key", "esc"))
    ks = KeyStop(key, rt.estop)
    why = ks.start()
    print(f"Emergency stop: press {key.upper()}" + (f"  (NOT available: {why})" if why else "")
          + ". The power switch always works.")
    if estop_after:
        threading.Timer(float(estop_after), rt.estop, args=("test timer",)).start()
    t0 = _time.monotonic()
    try:
        results = rt.run_steps(steps, switch_point=switch)
    except KeyboardInterrupt:
        rt.estop("Ctrl+C")
        results = rt.history[-len(steps):]
    total = round(_time.monotonic() - t0, 1)
    health = rt.health()
    print(f"\n  {'step':<5}{'target':<26}{'result':<12}{'time':>7}{'first move':>12}{'restarts':>10}  pill")
    for n, r in enumerate(results, 1):
        fm = "-" if r.first_motion_s is None else f"{r.first_motion_s:.1f} s"
        print(f"  {n:<5}{r.hole + ' -> bin ' + str(r.bin):<26}{r.outcome:<12}{r.seconds:>6.1f}s{fm:>12}"
              f"{r.restarts:>10}  {r.pill_held}")
        if r.note:
            print(f"       note: {r.note}")
    traces = [r.trace for r in results if getattr(r, "trace", "")]
    print(f"\n  all steps: {total} s, model loaded once (no reload between pills)")
    if traces:
        print(f"  30 Hz traces of each move (please send them): logs\\trace_{rt.run_stamp}_*.csv")
    print(f"  control loop: {health['loop_hz']} Hz (30 = on time)   policy turnaround: "
          f"{health['turnaround_ms']} ms (worst {health['turnaround_worst_ms']})   starved ticks: "
          f"{health['starved_ticks']}")
    out = resolve("logs") / f"runtime_test_{_time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"mock": mock, "switch": switch, "timings": rt.timings, "health": health,
                               "total_s": total, "results": [r.__dict__ for r in results]},
                              indent=2, default=str), encoding="utf-8")
    print(f"  details: {out}")
    if rt.state.get("state") in ("estop", "needs_home"):
        if mock or input("The arm stopped away from rest. ENTER = drive it home slowly (3 s), "
                         "n = leave it: ").strip().lower() != "n":
            print("  going home:", "ok" if rt.go_home() else "FAILED")
    ks.stop()
    print("Closing (the arm goes back to its start pose, then torque off)...")
    rt.close()
    return 0


def cmd_make_target_dataset(cfg, src) -> int:
    from robot.target_dataset import main_from_config
    ds = cfg["dataset"]
    if not src:
        src = f"{str(ds['dir']).rstrip('/')}/{ds.get('recorded_name', 'intuitive_pills_48')}"
    return main_from_config(cfg, src, dst=f"{str(ds['dir']).rstrip('/')}/{ds['name']}",
                            repo_id=f"{ds.get('repo_prefix', 'local')}/{ds['name']}")


def cmd_test_vla(cfg, policy, only_hole) -> int:
    """Run every hole x bin once and write down what happened (the accuracy table)."""
    import csv
    import time as _time
    if policy:
        cfg["vla"]["policy_path"] = policy
    lr = LeRobot(cfg)
    arm = Arm(cfg, lr)
    model = lr.find_policy()
    if model is None:
        print("[ERROR] No trained model found.")
        return 1
    holes = [only_hole] if only_hole else list(cfg["scene"]["holes"])
    pairs = [(h, b) for h in holes for b in range(1, int(cfg["scene"]["bins"]) + 1)]
    print(f"\nModel: {model}\n{len(pairs)} tests. Before each: pills in ALL holes, bins empty, "
          "arm in its rest pose.\n")
    out = resolve("logs") / f"vla_test_{model.parent.name}_{_time.strftime('%Y%m%d_%H%M%S')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    rt = None
    if cfg.get("_v2") and persistent(cfg):
        # v2: the model is loaded ONCE for all tests (v1 loaded it again for every test)
        if not ask_arm_moves("The arm moves once per test, after you press ENTER."):
            return 0
        rt = make_runtime(cfg, policy=str(model))
    for n, (hole, bin_) in enumerate(pairs, 1):
        print(f"--- Test {n} of {len(pairs)}:  {hole.upper()} hole -> BIN {bin_} ---")
        if input("ENTER = run   s = skip   q = quit : ").strip().lower() in ("q", "s"):
            if rows and input("Quit now? [y/N] ").strip().lower() == "y":
                break
            continue
        t0 = _time.time()
        extra = {}
        if rt is not None:
            r = rt.move(hole, bin_)
            code = 0 if r.ok else 1
            extra = {"runtime_outcome": r.outcome, "left_rest_s": r.first_motion_s,
                     "restarts": r.restarts, "pill_in_gripper": r.pill_held}
            print(f"   runtime: {r.outcome}, left rest after {r.first_motion_s} s, pill in gripper: {r.pill_held}")
            if rt.state.get("state") in ("estop", "needs_home"):
                input("The arm stopped away from rest. ENTER = drive it home slowly: ")
                rt.go_home()
        else:
            code = run(lr.rollout_cmd(arm.prompt(None, hole, bin_), hole=hole, bin_=bin_))
        secs = round(_time.time() - t0, 1)
        print("What happened?  1 = correct hole AND bin   2 = correct hole, missed the pill")
        answer = input("               3 = wrong hole           4 = wrong bin          : ").strip()
        result = {"1": "success", "2": "missed_grasp", "3": "wrong_hole", "4": "wrong_bin"}.get(answer, "other")
        rows.append({"hole": hole, "bin": bin_, "result": result, "seconds": secs, "exit_code": code, **extra})
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if rt is not None:
        rt.close()
    ok = sum(r["result"] == "success" for r in rows)
    print(f"\nResult: {ok} of {len(rows)} successful ({100 * ok / max(1, len(rows)):.0f} %)")
    for r in rows:
        print(f"  {r['hole']:<13} -> bin {r['bin']}   {r['result']}")
    print(f"Saved: {out}\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Intuitive Robot", epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to another config.yaml")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("check", "setup-voice", "status"):
        sub.add_parser(name)
    for name in ("setup-scene", "look"):
        sp = sub.add_parser(name)
        sp.add_argument("--image", default=None, help="use a saved picture instead of the camera")
        if name == "look":
            sp.add_argument("--no-vlm", action="store_true", help="OpenCV only")
        else:
            sp.add_argument("--points", default=None,
                            help='type the positions instead of clicking: "x,y x,y ..."')
    sub.add_parser("plan").add_argument("--force", action="store_true")
    sub.add_parser("record").add_argument("--count", type=int, default=0,
                                          help="stop after this many episodes")
    sub.add_parser("mark-bad").add_argument("episode", type=int)
    sp = sub.add_parser("make-target-dataset")
    sp.add_argument("--src", default="", help="recorded dataset folder (default from config.yaml)")
    sub.add_parser("check-labels")
    sp = sub.add_parser("check-model")
    sp.add_argument("--policy", default="", help="a pretrained_model folder (default: newest)")
    sp.add_argument("--episodes", type=int, default=16)
    sp.add_argument("--num-steps", type=int, default=0, help="flow-matching steps (0 = as trained, 10)")
    sp = sub.add_parser("compare-models", help="Phase 5: offline numbers of several models in one table")
    sp.add_argument("models", nargs="*", help="pretrained_model folders or training output folders "
                    "(default: the model in use + every checkpoint of the trimmed training)")
    sp.add_argument("--episodes", type=int, default=16)
    sp.add_argument("--num-steps", type=int, default=5, help="flow-matching steps (5 = as the runtime)")
    sp = sub.add_parser("test-vla")
    sp.add_argument("--policy", default="", help="a pretrained_model folder (default: newest)")
    sp.add_argument("--hole", default="", help="test only this hole")
    sp = sub.add_parser("train")
    sp.add_argument("--resume", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--trimmed", action="store_true", help="Phase 5: train on the trimmed copy (trim-dataset)")
    sp.add_argument("--gpu", type=int, default=None, help="train on this GPU only (0 or 1)")
    sp = sub.add_parser("runtime-test", help="v2: load once, several moves in a row")
    sp.add_argument("--mock", action="store_true", help="no arm: pretend motors + recorded pictures")
    sp.add_argument("--steps", default="", help='e.g. "top left:1, top right:2, bottom left:1"')
    sp.add_argument("--switch", default="", choices=["", "rest", "release"])
    sp.add_argument("--estop-after", type=float, default=0, help="test: emergency stop after N seconds")
    sp.add_argument("--policy", default="", help="a pretrained_model folder (default: newest)")
    sp.add_argument("--frozen", action="store_true", help="mock test: motors ignore commands (stall test)")
    sp.add_argument("--num-steps", type=int, default=0, help="flow-matching steps (0 = config / as trained)")
    sp.add_argument("--rtc-horizon", type=int, default=0,
                    help="RTC execution_horizon, how strongly a new chunk follows the last plan (0 = config)")
    sp = sub.add_parser("make-mock-frames")
    sp.add_argument("--episode", type=int, default=0)
    sp.add_argument("--seconds", type=float, default=8)
    sub.add_parser("phase-check")
    sp = sub.add_parser("trim-dataset", help="Phase 5: idle time of the recordings + a trimmed copy (original unchanged)")
    sp.add_argument("--analyse", action="store_true", help="only measure, write nothing")
    sp.add_argument("--keep", type=float, default=None, help="seconds of rest kept before/after (config trim.keep_s)")
    sp = sub.add_parser("eval-agent", help="Phase 4: the evaluation sentences against the real LLM (no arm)")
    sp.add_argument("--model", default="", help="another pulled Ollama model, e.g. qwen2.5:3b")
    sp = sub.add_parser("latency", help="Phase 4: reply times of the whole robot at the desk (pretend arm)")
    sp.add_argument("--play", action="store_true", help="also play the robot's voice")
    sp = sub.add_parser("gpu-report", help="measure GPU memory and speed of every model")
    sp.add_argument("--skip", default="", help="comma list of parts to skip: vla,llm,vlm,whisper,load")
    sp = sub.add_parser("move")
    sp.add_argument("--color", default=None)
    sp.add_argument("--bin", type=int, required=True)
    sp.add_argument("--hole", default=None, help='e.g. "top left". Empty = find it by camera')
    sp.add_argument("--dry-run", action="store_true")
    for name in ("chat", "voice"):
        sp = sub.add_parser(name)
        sp.add_argument("--sim", nargs="?", const="red,blue,green,black", default=None,
                        help="test without robot. Optional colours per hole, e.g. red,blue,empty,black")
        sp.add_argument("--no-live", action="store_true", help="no live window / live detection")
    sp = sub.add_parser("live", help="live camera window + detection + spoken scene changes (no arm)")
    sp.add_argument("--sim", nargs="?", const="red,,,blue", default=None,
                    help="pretend table instead of the camera, e.g. red,,,blue")
    sp.add_argument("--quiet", action="store_true", help="print the scene changes instead of speaking")
    sp.add_argument("--no-window", action="store_true", help="no window (detection + speech only)")
    sp.add_argument("--wrist", action="store_true", help="also show the wrist camera")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    cfg = load_config(args.config)
    from robot.runtime import lerobot_version
    if lerobot_version() >= (0, 7):
        # env robot_v2: put each model on its GPU (config.yaml gpus) BEFORE PyTorch starts.
        # (lerobot_version() only reads package metadata: it does not import PyTorch.)
        from robot.gpu_plan import apply_process_env
        apply_process_env(cfg)
        cfg["_v2"] = True
    try:
        if args.cmd == "runtime-test":
            if args.num_steps:
                cfg.setdefault("runtime", {}).setdefault("policy_overrides", {})
                cfg["runtime"]["policy_overrides"] = {**(cfg["runtime"]["policy_overrides"] or {}),
                                                      "num_steps": args.num_steps}
            if args.rtc_horizon:
                cfg.setdefault("runtime", {}).setdefault("rtc", {})["execution_horizon"] = args.rtc_horizon
            return cmd_runtime_test(cfg, args.mock, args.steps, args.switch, args.estop_after,
                                    args.policy or None, args.frozen)
        if args.cmd == "make-mock-frames":
            from robot.mock_frames import make
            print("Saved:", make(cfg, args.episode, args.seconds))
            return 0
        if args.cmd == "trim-dataset":
            from robot.trim_dataset import main_from_config as trim_dataset
            return trim_dataset(cfg, analyse_only=args.analyse, keep_s=args.keep)
        if args.cmd == "phase-check":
            from robot.phase_check import main_from_config as phase_check
            return phase_check(cfg)
        if args.cmd == "eval-agent":
            from robot.eval_agent import main_from_config as eval_agent
            return eval_agent(cfg, args.model)
        if args.cmd == "latency":
            from robot.latency_report import main_from_config as latency
            return latency(cfg, build_agent, Warmup, WHISPER_HINT, play=args.play)
        if args.cmd == "gpu-report":
            from robot.gpu_report import main_from_config as gpu_report
            return gpu_report(cfg, [s.strip() for s in args.skip.split(",") if s.strip()])
        if args.cmd == "check":
            return cmd_check(cfg)
        if args.cmd == "setup-voice":
            from robot.speech import download_voice
            return 0 if download_voice(cfg) else 1
        if args.cmd == "setup-scene":
            return cmd_setup_scene(cfg, args.image, args.points)
        if args.cmd == "look":
            return cmd_look(cfg, args.image, args.no_vlm)
        if args.cmd == "plan":
            return cmd_plan(cfg, args.force)
        if args.cmd == "status":
            return cmd_status(cfg)
        if args.cmd == "record":
            return cmd_record(cfg, args.count)
        if args.cmd == "mark-bad":
            ok = PlanStore(cfg).mark_bad(args.episode)
            print("Marked bad." if ok else "No recorded episode with that number.")
            return 0 if ok else 1
        if args.cmd == "train":
            return cmd_train(cfg, args.resume, args.dry_run, trimmed=args.trimmed, gpu=args.gpu)
        if args.cmd == "move":
            return cmd_move(cfg, args.color.lower() if args.color else None, args.bin, args.hole,
                            args.dry_run)
        if args.cmd == "make-target-dataset":
            return cmd_make_target_dataset(cfg, args.src)
        if args.cmd == "check-labels":
            from robot.check_labels import main_from_config as check_labels
            return check_labels(cfg)
        if args.cmd == "check-model":
            from robot.check_model import main_from_config as check_model
            return check_model(cfg, args.policy, args.episodes, args.num_steps)
        if args.cmd == "compare-models":
            from robot.check_model import compare_from_config
            return compare_from_config(cfg, args.models, args.episodes, args.num_steps)
        if args.cmd == "test-vla":
            return cmd_test_vla(cfg, args.policy, args.hole)
        if args.cmd == "chat":
            return cmd_dialog(cfg, False, args.sim, not args.no_live)
        if args.cmd == "voice":
            return cmd_dialog(cfg, True, args.sim, not args.no_live)
        if args.cmd == "live":
            return cmd_live(cfg, args.sim, args.quiet, not args.no_window, args.wrist)
        ap.print_help()
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
