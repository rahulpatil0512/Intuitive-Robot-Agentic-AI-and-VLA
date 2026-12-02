"""The terminal front-end (python main.py chat / voice) and the camera-only live view (live).

chat and voice run the very same robot as the app window (robot/app/robot_app.py); only the
input and output are the terminal: type (chat) or speak (voice), the robot's lines are printed.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

from robot.app.assemble import SAFETY, ask_arm_moves, config_mock, sim_command
from robot.app.robot_app import RobotApp


def _print_progress(app: RobotApp, done: threading.Event) -> None:
    shown: Dict[str, str] = {}
    while not done.wait(0.3):
        for p in list(app.parts.values()):
            key = p["status"]
            if shown.get(p["name"]) == key or key == "waiting":
                continue
            shown[p["name"]] = key
            tag = {"loading": " .. ", "ok": " OK ", "failed": "FAIL"}.get(key, key)
            detail = p.get("detail") or ""
            print(f"  [{tag}] {p['name']:<20} {detail}")


def cmd_dialog(cfg: Dict[str, Any], voice_mode: bool, sim: Optional[str], live_on: bool = True) -> int:
    """Talk to the robot in the terminal: type (chat) or speak (voice)."""
    if sim is None and not config_mock(cfg) and \
            not ask_arm_moves("The arm moves only when you ask the robot to move a pill."):
        print("Not started. The arm did not move.")
        return 0
    app = RobotApp(cfg, sim=sim, voice=voice_mode, listen=voice_mode, window=live_on)
    print("\nLoading everything once (nothing reloads later) ...")
    loaded = threading.Event()
    printer = threading.Thread(target=_print_progress, args=(app, loaded), daemon=True)
    printer.start()
    ok = app.load()
    loaded.set()
    printer.join(timeout=1)
    if not ok:
        print(f"\n[ERROR] {app.error}")
        return 1
    print(f"\nReady in {app.load_s} s." + (f"  Simulation: {sim}" if sim is not None else ""))
    print(SAFETY)
    print("Say or type 'stop' at any time: the arm stops at once (Esc works too). 'wait' / 'continue' "
          "pause and go on. 'go home' after a stop. 'goodbye' ends.")
    if sim is not None:
        print("Change the pretend table while you chat:  !put red top left   !take top left   "
              "!drop yellow (on the table)   !bin blue 1   !clear   !table")
    typing = {"on": False}

    def show(item: Dict[str, Any]) -> None:
        who, text = item["who"], item["text"]
        if who == "person" and item.get("source") == "keyboard":
            return                                    # you just typed it
        line = {"robot": f"robot> {text}", "person": f"you  > {text}"}.get(who, f"       ({text})")
        print(("\n" if typing["on"] else "") + line)
        if typing["on"]:
            print("you  > ", end="", flush=True)
    for item in app.feed.since(0):
        show(item)
    app.feed.listeners.append(show)
    try:
        if voice_mode:
            print("\n[listening all the time - speak whenever you want. Ctrl+C ends]")
            while not app.ended.wait(0.5):
                if app.ears is not None and app.ears.error:
                    print(f"[ERROR] microphone: {app.ears.error}")
                    return 1
            return 0
        while not app.ended.is_set():
            typing["on"] = True
            try:
                text = input("\nyou  > ").strip()
            except (KeyboardInterrupt, EOFError):
                print()
                return 0
            finally:
                typing["on"] = False
            if not text:
                continue
            if text.startswith("!") and sim is not None:
                print(app.sim_table(text))
                continue
            app.say(text)
            time.sleep(0.05)
            if app.session is not None and app.session.done.is_set():
                app.ended.wait(20)                    # let the goodbye be said, then end
        return 0
    except KeyboardInterrupt:
        print()
        return 0
    finally:
        print("Ending the session (arm home, motors off) ...")
        app.close()


def cmd_live(cfg: Dict[str, Any], sim: Optional[str], quiet: bool, window: bool, wrist: bool) -> int:
    """Live window + continuous detection + spoken scene changes. No arm, no LLM.

    The cameras are opened ONCE here (one reader thread per camera). Do not run it at the
    same time as the robot: the robot owns the cameras then.
    """
    from robot.senses.live import Announcer, CameraFrames, LivePerception, LiveView, SimTable, live_cfg
    from robot.senses.perception import Eyes
    from robot.senses.speech import Silent, Voice
    holes = list(cfg["scene"]["holes"])
    cfg["live"] = {**(cfg.get("live") or {}), "wrist": bool(wrist or live_cfg(cfg)["wrist"])}
    table = None
    if sim is not None:
        colors = [c.strip() for c in sim.split(",")]
        table = SimTable(holes, {h: (colors[i] if i < len(colors) and colors[i] not in ("empty", "-") else "")
                                 for i, h in enumerate(holes)})
        frames: Any = table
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
            print("Change the pretend table:  !put red top left   !take top left   !drop yellow   !bin blue 1   "
              "(ENTER alone = quit)")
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
