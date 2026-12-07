"""The setup, data, training and test commands of main.py (python main.py --help).

None of them is needed while the robot runs; the running robot is robot/app/.
"""
from __future__ import annotations

import sys
from pathlib import Path

from robot.app.assemble import ask_arm_moves, config_mock, make_models, make_runtime
from robot.brain.llm import Ollama
from robot.config import resolve
from robot.tools.lerobot_cli import LeRobot, run, show, unknown_flags
from robot.tools.plan import PlanStore, balance_report, scene_text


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


def cmd_check(cfg) -> int:
    print("\n--- Intuitive Robot: setup check ---")
    lr = LeRobot(cfg)
    for label, cmd in (("lerobot-record ", lr.record_cmd("test", resume=False)),
                       ("lerobot-train  ", lr.train_cmd())):
        unknown = unknown_flags(cmd)
        if unknown is None:
            print(f"  [FAIL] {label}: could not be started. Run 'conda activate robot_v2' first, "
                  "or put the full path in config.yaml.")
        elif unknown:
            print(f"  [WARN] {label}: not found in its --help: {unknown}")
            print(f"         Can be a false alarm. If the real command fails, send me the output "
                  f"of '{cmd[0]} --help'.")
        else:
            print(f"  [ OK ] {label}: found, all options known")
    from robot.body.runtime import import_plugin, lerobot_version, persistent_available
    from robot.gpu_plan import gpu_memory, plan
    ok = persistent_available()
    print(f"  [{' OK ' if ok else 'FAIL'}] Runtime: LeRobot {'.'.join(map(str, lerobot_version()))} "
          + ("(model loaded once)" if ok else "- needs LeRobot 0.7: conda activate robot_v2"))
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
    from robot.senses.perception import Eyes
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
    whisper_gpu = (cfg.get("gpus") or {}).get("whisper")
    print(f"  [ OK ] Whisper {cfg['stt'].get('model_size', 'medium')}: own process"
          + (f", GPU {whisper_gpu}" if whisper_gpu is not None else ""))
    print("  [ OK ] Planner: the LLM plans, fixed code checks every plan (robot/brain/planner.py); "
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
    from robot.senses.speech import Voice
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
    from robot.senses.perception import setup_scene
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
    from robot.senses.perception import Eyes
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


def cmd_plan(cfg, force) -> int:
    store = PlanStore(cfg)
    if store.exists() and not force:
        plan = store.load()
        print(f"\nPlan already exists: {store.plan_file}   (--force makes a new one)")
    else:
        if store.exists() and store.done_ids():
            from robot.tools.plan import make_plan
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


def cmd_models(cfg) -> int:
    """Every trained model: which LeRobot policy, which checkpoint, can it drive this arm."""
    from robot.body.models import list_models
    models = list_models(cfg)
    if not models:
        print("No trained model found in", cfg["training"].get("output_dir", "outputs/train"))
        return 1
    print(f"{'':2}{'model':<64}{'runs':<6}{'MB':>6}  note")
    for m in models:
        mark = "*" if m.default else " "
        note = m.why_not if not m.usable else ("trimmed data, starts at once" if m.trimmed else "waits at rest first")
        print(f"{mark} {m.label:<64}{m.inference:<6}{m.size_mb:>6.0f}  {note}")
        print(f"    {m.path}")
    print("\n* = default (vla.policy_path). Pick another one on the app's start screen, or:\n"
          "  start_robot.bat --policy <path>")
    return 0


def cmd_train(cfg, resume, dry, trimmed=False, gpu=None) -> int:
    import os as _os
    if trimmed:
        err = use_trimmed_dataset(cfg)
        if err:
            print(f"[ERROR] trimmed dataset: {err}")
            return 1
    if gpu is not None:
        # one training per GPU (multi-GPU training of ONE model does not work on Windows here:
        # no NCCL, and gloo crashes on GPU tensors - measured 26 Nov, docs/PHASE5_REPORT.md)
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
    if sys.platform == "win32" and Path(cmd[0]).stem.lower() == "lerobot-train":
        # LeRobot 0.7 makes checkpoints/last a symlink: Windows refused it after checkpoint 005000
        # (WinError 1314, 27 Nov). The launcher runs the same lerobot-train with a junction instead.
        print("(started through robot/tools/train_launcher.py: the same lerobot-train, with a Windows-safe "
              "checkpoints\\last link)")
        cmd = [sys.executable, "-m", "robot.tools.train_launcher"] + cmd[1:]
    return run(cmd)


def cmd_move(cfg, color, bin_, hole, dry) -> int:
    """One pick-and-place without voice (the camera finds the pill, or --hole)."""
    if hole is None and color is None:
        print("[ERROR] Give --color (the camera finds the pill) or --hole (no camera).")
        return 1
    if hole is None:
        from robot.senses.perception import Eyes
        _, vlm = make_models(cfg)
        scene = Eyes(cfg, vlm).look()
        print(scene.describe())
        match = [h for h in scene.occupied() if h.color == color]
        if len(match) != 1:
            print(f"[ERROR] Found {len(match)} {color} pills. Use --hole \"top left\" to choose.")
            return 1
        hole = match[0].name
    prompt = str(cfg["vla"]["prompt"]).format(color=color or "", hole=hole, bin=int(bin_))
    print(f"Sentence for the VLA: {prompt}")
    print(f"Model: {LeRobot(cfg).find_policy()}")
    if dry:
        return 0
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


def cmd_runtime_test(cfg, mock, steps_text, switch, estop_after, policy, frozen) -> int:
    """Phase 2 test: load ONCE, then several pick-and-places in a row, no reload."""
    import json
    import threading
    import time as _time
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
    if not mock and not ask_arm_moves("Put a pill in each of these holes (the bins may hold pills)."):
        print("Stopped. The arm did not move.")
        return 0
    rt = make_runtime(cfg, mock=mock, policy=policy)
    from robot.body.estop import KeyStop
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
    from robot.tools.target_dataset import main_from_config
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
    model = lr.find_policy()
    if model is None:
        print("[ERROR] No trained model found.")
        return 1
    holes = [only_hole] if only_hole else list(cfg["scene"]["holes"])
    pairs = [(h, b) for h in holes for b in range(1, int(cfg["scene"]["bins"]) + 1)]
    print(f"\nModel: {model}\n{len(pairs)} tests. Before each: pills in ALL holes (the bins may hold pills), "
          "arm in its rest pose.\n")
    out = resolve("logs") / f"vla_test_{model.parent.name}_{_time.strftime('%Y%m%d_%H%M%S')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    # the model is loaded ONCE for all tests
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
        r = rt.move(hole, bin_)
        code = 0 if r.ok else 1
        extra = {"runtime_outcome": r.outcome, "left_rest_s": r.first_motion_s,
                 "restarts": r.restarts, "pill_in_gripper": r.pill_held}
        print(f"   runtime: {r.outcome}, left rest after {r.first_motion_s} s, pill in gripper: {r.pill_held}")
        if rt.state.get("state") in ("estop", "needs_home"):
            input("The arm stopped away from rest. ENTER = drive it home slowly: ")
            rt.go_home()
        secs = round(_time.time() - t0, 1)
        print("What happened?  1 = correct hole AND bin   2 = correct hole, missed the pill")
        answer = input("               3 = wrong hole           4 = wrong bin          : ").strip()
        result = {"1": "success", "2": "missed_grasp", "3": "wrong_hole", "4": "wrong_bin"}.get(answer, "other")
        rows.append({"hole": hole, "bin": bin_, "result": result, "seconds": secs, "exit_code": code, **extra})
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    rt.close()
    ok = sum(r["result"] == "success" for r in rows)
    print(f"\nResult: {ok} of {len(rows)} successful ({100 * ok / max(1, len(rows)):.0f} %)")
    for r in rows:
        print(f"  {r['hole']:<13} -> bin {r['bin']}   {r['result']}")
    print(f"Saved: {out}\n")
    return 0
