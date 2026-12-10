"""Build the running robot ONCE: arm runtime, eyes, brain, hands, live detection.

Everything is loaded at the start (in parallel where possible) and nothing is reloaded
later. Used by the app window (robot/app/robot_app.py), the terminal (chat / voice) and
the latency report.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from robot.brain.llm import Ollama
from robot.config import resolve

log = logging.getLogger(__name__)

SAFETY = ("Before the arm moves: no hands or large objects in its way, arm in its rest pose, "
          "one hand near the power switch. Pills may lie anywhere (holder, bins, table).")
WHISPER_HINT = ("Pick the red pill and put it in bin 2. Top left, top right, bottom left, bottom right. "
                "Blue pill, green pill, black pill, white pill, yellow pill. Bin 1, bin 2. "
                "Stop. Wait. Continue. Go home.")

Progress = Callable[[str, str, str], None]          # (part, "loading" | "ok" | "failed", detail)


def _no_progress(part: str, status: str, detail: str = "") -> None:
    return None


def ask_arm_moves(what: str = "") -> bool:
    """The rule: before the arm moves, ask and wait for a yes (terminal)."""
    print("\n" + SAFETY)
    if what:
        print(what)
    return input("Ready? Arm will move. Type y and ENTER: ").strip().lower() in ("y", "yes")


def config_mock(cfg) -> bool:
    return bool((cfg.get("runtime") or {}).get("mock", False))


def make_runtime(cfg, mock=None, policy=None, quiet=False, on_event=None):
    """Load the arm runtime once: policy + arm (or mock) + warm-up. Prints what takes how long."""
    mock = config_mock(cfg) if mock is None else bool(mock)
    from robot.body.runtime import VLARuntime, persistent_available
    from robot.gpu_plan import plan
    if not persistent_available():
        raise RuntimeError("This needs LeRobot 0.7 (conda activate robot_v2).")

    def printer(kind, d):
        if on_event is not None:
            on_event(kind, d)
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
    rt = VLARuntime(cfg, mock=mock, policy_path=policy, on_event=printer, device=dev, log_dir=resolve("logs"))
    if not quiet:
        print(f"Loading the VLA once ({'MOCK arm, no hardware' if mock else 'real arm'}, device {dev}) ...")
    t = rt.load()
    if not quiet:
        print(f"  loaded in {t['total_load_s']} s  (policy + connect {t['load_policy_and_connect_s']} s, "
              f"warm-up {t.get('warmup_s', 0)} s, inferences {t.get('warmup_inferences_ms')} ms)")
        print(f"  model: {rt.policy_used}")
        if t.get("vla_gpu"):
            print(f"  VLA GPU: {t['vla_gpu']}, {t.get('vla_gpu_mem_mib')} MiB for the model")
    return rt


def make_models(cfg):
    """The LLM and the VLM, each on the Ollama server of its GPU (config.yaml gpus)."""
    if cfg.get("gpus") and (cfg["gpus"] or {}).get("manage_ollama", True):
        from robot.gpu_plan import model_url
        return Ollama(cfg["llm"], base_url=model_url(cfg, "llm")), Ollama(cfg["vlm"], base_url=model_url(cfg, "vlm"))
    return Ollama(cfg["llm"]), Ollama(cfg["vlm"], base_url=cfg["llm"].get("base_url"))


def overhead_frame(cfg, runtime):
    """The newest overhead picture from the robot's own camera (BGR for OpenCV)."""
    import cv2
    name = str(cfg["cameras"].get("overhead_name", "camera1"))
    return lambda: cv2.cvtColor(runtime.robot.latest_frame(name), cv2.COLOR_RGB2BGR)


class Warmup:
    """Load several parts at the same time (threads) and remember how long each took."""

    def __init__(self, progress: Optional[Progress] = None) -> None:
        self.threads: List[threading.Thread] = []
        self.times: Dict[str, float] = {}
        self.errors: Dict[str, str] = {}
        self.progress = progress or _no_progress

    def run(self, name: str, fn: Callable[[], Any]) -> None:
        self.progress(name, "loading", "")

        def go() -> None:
            t0 = time.monotonic()
            try:
                fn()
                self.times[name] = round(time.monotonic() - t0, 1)
                self.progress(name, "ok", f"{self.times[name]} s")
            except Exception as exc:  # noqa: BLE001
                self.errors[name] = f"{type(exc).__name__}: {exc}"
                self.progress(name, "failed", self.errors[name])
        t = threading.Thread(target=go, name=f"warm-{name}", daemon=True)
        t.start()
        self.threads.append(t)

    def join(self, timeout: float = 240.0) -> None:
        end = time.monotonic() + timeout
        for t in self.threads:
            t.join(max(0.0, end - time.monotonic()))
        self.threads = [t for t in self.threads if t.is_alive()]

    def report(self) -> str:
        parts = [f"{k} {v} s" for k, v in self.times.items()]
        parts += [f"{k} FAILED ({v})" for k, v in self.errors.items()]
        parts += [f"{t.name[5:]} still loading" for t in self.threads]
        return "Loaded: " + (", ".join(parts) or "nothing to load")


def warm_models(cfg, llm, vlm, warm: Warmup) -> None:
    """Load the LLM (with the planner's fixed instructions, so Ollama keeps them in its prompt
    cache) and the VLM into their GPUs now. First VLM answer cold: 36 s."""
    from robot.brain.planner import View, system_prompt, user_message
    holes = [h.lower() for h in cfg["scene"]["holes"]]
    n_bins = int(cfg["scene"]["bins"])
    if getattr(llm, "enabled", False):
        view = View(holes=holes, n_bins=n_bins, table={h: {"occupied": False} for h in holes})
        if str(cfg.get("agent", {}).get("understanding", "reasoner")).lower() == "reasoner":
            # understanding v2: load the model with the reasoner's prompt (Ollama keeps it in its
            # prompt cache, so the first real sentence is fast); long timeout: the first load from disk
            from robot.brain.reasoner import PLAN_SCHEMA, system_prompt as reasoner_prompt, world_from_view
            text = world_from_view(view).text() + '\nThe person says: "hello"'

            def warm_llm() -> None:
                timeout, llm.timeout = llm.timeout, max(llm.timeout, 180.0)
                try:
                    llm.chat_json(reasoner_prompt(n_bins), text, schema=PLAN_SCHEMA)
                finally:
                    llm.timeout = timeout
            warm.run("Language model", warm_llm)
        else:
            warm.run("Language model", lambda: llm.chat_json(system_prompt(holes, n_bins), user_message(view, "hello")))
    if getattr(vlm, "enabled", False):
        def vlm_warm() -> None:
            import cv2
            import numpy as np
            png = cv2.imencode(".png", np.full((64, 64, 3), 200, np.uint8))[1].tobytes()
            vlm.chat_json("Reply {}", "Reply {}", [png])
        warm.run("Vision model", vlm_warm)


def sim_command(table, text: str, holes) -> str:
    """Simulation only: change the pretend table, e.g. '!put red top left', '!take top left'."""
    usage = ("Commands: !put <colour> <hole>   !take <hole>   !drop <colour> (on the table)   "
             "!bin <colour> <bin>   !clear (bins and table)   !table")
    words = text[1:].strip().lower().split()
    if not words:
        return usage
    hole = " ".join(words[2:] if words[0] == "put" else words[1:])
    if words[0] == "put" and len(words) >= 3 and hole in holes:
        table.put(words[1], hole)
        return f"(pretend table: {words[1]} pill put into the {hole} hole)"
    if words[0] == "take" and hole in holes:
        table.take(hole)
        return f"(pretend table: the {hole} hole is empty now)"
    if words[0] == "drop" and len(words) == 2 and hasattr(table, "drop"):
        table.drop(words[1])
        return f"(pretend table: a {words[1]} pill lies on the table)"
    if words[0] == "bin" and len(words) == 3 and words[2].isdigit() and hasattr(table, "to_bin"):
        table.to_bin(words[1], int(words[2]))
        return f"(pretend table: a {words[1]} pill put into bin {words[2]} by hand)"
    if words[0] == "clear" and hasattr(table, "clear_outside"):
        table.clear_outside()
        return "(pretend table: bins emptied, table cleared)"
    if words[0] == "table":
        return f"(pretend table: {table.layout}, bins {table.bins}, on the table {getattr(table, 'loose', [])})"
    return usage


def vlm_confirmed(agent, key) -> Optional[bool]:
    """Is the pill (where, colour) outside the holder confirmed by the VLM-checked scene reading?
    True / False (not a pill) / None (not checked yet). No VLM: True (OpenCV alone decides)."""
    r = getattr(agent, "scene_reader", None)
    if r is None or r.vlm is None:
        return True
    latest = r.latest
    if latest is None:
        return None
    where, color = key
    places = ("table", "holder top", "bin edge", "floor") if where == "table" else (where, "bin edge")
    if any(t.color == color and t.on in places for t in latest.things):
        return True
    return None if time.time() - latest.t > 4.0 else False


def attach_live(cfg, agent, eyes, frames, busy, status, ears=None, window=None):
    """Continuous detection + spoken scene changes (+ the OpenCV/Tk live window). Returns
    (closers, live perception)."""
    from robot.senses.live import Announcer, LivePerception, LiveView, live_cfg
    from robot.senses.mouth import LOW, Mouth
    lc = live_cfg(cfg)
    window = lc["window"] if window is None else bool(window)
    closers: List[Callable[[], None]] = []
    live = LivePerception(eyes, frames, cfg, busy=busy).start()
    closers.append(live.stop)
    eyes.live = live                       # the agent now always uses the live scene
    # 8 Dec: a hand in the arm's way -> the arm holds (robot/body/hand_guard.py)
    from robot.body.hand_guard import HandGuard
    from robot.brain.agent import _HandsVoice
    guard = HandGuard(cfg, agent.arm, say=_HandsVoice(agent).say,
                      busy=lambda: bool(agent.hands.busy() or busy()), log_event=agent.log_event)
    live.add_hand_listener(guard.on_hand)
    agent.hand_guard = guard
    live.on_align = lambda info: agent.log_event("scene_align", info)

    def can_speak() -> bool:               # never while busy, moving or while the person talks
        talking = isinstance(agent.voice, Mouth) and agent.voice.busy()
        # 7 Dec: also not while a task is under way (between two picks the arm rests for a moment)
        return (not agent.busy and not busy() and not talking and not agent.hands.busy()
                and not (ears is not None and getattr(ears(), "active", False)))

    mouth = isinstance(agent.voice, Mouth)

    def said(text: str) -> None:
        agent.last_said = text
        if getattr(agent, "typing", False) and not mouth:
            print()

    def reprompt(text: str) -> None:
        if getattr(agent, "typing", False) and not mouth:
            print("you  > ", end="", flush=True)

    voice = agent.voice.channel(LOW) if mouth else agent.voice
    ann = Announcer(cfg, live, voice, can_speak=can_speak, on_said=said,
                    log_event=agent.log_event, after_said=reprompt,
                    confirmed=lambda key: vlm_confirmed(agent, key))
    closers.insert(0, ann.start().stop)
    if window:
        def talk(kind: str) -> None:       # space in the live window = push-to-talk
            e = ears() if callable(ears) else None
            if e is None or not getattr(e, "ptt", False):
                return
            {"down": e.press, "up": e.release, "tap": e.tap}[kind]()

        view = LiveView(cfg, frames, eyes, live, status=status,
                        chat=lambda: (agent.last_heard, agent.last_said),
                        plan=agent.plan_overlay, talk=talk).start()
        closers.insert(0, view.stop)
    return closers, live


def build_agent(cfg, voice, sim, ears=None, live_on=True, sync=True, warm=None,
                confirm: Optional[Callable[[], bool]] = None, progress: Optional[Progress] = None,
                window: Optional[bool] = None):
    """Make every part and wire them together. Returns the agent (brain), with
    agent.closers, agent.frames, agent.live, agent.runtime, agent.sim_table set.

    sim: None = the real arm and camera; "red,blue,..." = a pretend table (no hardware).
    ears: a function returning the ears (they are made after the agent), or None.
    warm: a Warmup; the LLM/VLM load in it while the arm loads (join it before the greeting).
    confirm: asked before the real arm is connected (terminal: "Ready? Arm will move.").
    window: show the OpenCV/Tk live window (None = config.yaml live.window).
    """
    from robot.brain.agent import Agent
    from robot.body.sim import SimArm, SimEyes
    from robot.gpu_plan import OllamaServers
    from robot.senses.live import live_cfg
    progress = progress or _no_progress
    closers: List[Callable[[], None]] = []
    live_on = bool(live_on and live_cfg(cfg)["enabled"])
    live_parts = None                      # (eyes, frames, busy, status) for attach_live
    sim_table = None
    runtime = None
    key_ok = False                         # the system-wide Esc key stop runs
    warm = warm if warm is not None else Warmup(progress)
    progress("Ollama servers", "loading", "")
    servers = OllamaServers(cfg)
    started = servers.start()
    closers.append(servers.stop)
    progress("Ollama servers", "ok", ", ".join(f"GPU {k}: {v}" for k, v in (started or {}).items())
             if isinstance(started, dict) else str(started or ""))
    llm, vlm = make_models(cfg)
    for label, model in (("Language model", llm), ("Vision model", vlm)):
        st = model.status()
        if st != "ok":
            log.warning("%s %s - the robot still works with its fixed rules%s", label, st,
                        " and OpenCV" if label == "Vision model" else "")
            progress(label, "failed", f"{st} (fixed rules are used instead)")
            model.enabled = False
    warm_models(cfg, llm, vlm, warm)       # in the background, while the arm loads
    stop_holder: Dict[str, Callable[[str], None]] = {}
    if sim is not None:
        colors = [c.strip() for c in sim.split(",")]
        holes = list(cfg["scene"]["holes"])
        layout = {h: (colors[i] if i < len(colors) and colors[i] not in ("empty", "-", "") else "")
                  for i, h in enumerate(holes)}
        progress("Arm", "loading", "simulation")
        if live_on:
            # the pretend table is DRAWN as a camera picture, so the real detection code runs
            from robot.senses.live import SimTable
            from robot.senses.perception import Eyes
            table = sim_table = SimTable(holes, layout)
            eyes = Eyes(cfg, vlm, frame_source=table.render, scene_map=table.scene_map(cfg),
                        reference=table.reference())
            arm = SimArm(table, move_s=float(live_cfg(cfg)["sim_move_s"]))
            # pretend an anywhere model (point targets) in the simulator: live.sim_picks_anywhere
            arm.picks_anywhere = bool((cfg.get("live") or {}).get("sim_picks_anywhere", False))
            live_parts = (eyes, table, arm.busy, arm.status)
        else:
            eyes = SimEyes(layout)
            arm = SimArm(eyes)
        progress("Arm", "ok", "simulation (no motors, no camera)")
    else:
        from robot.body.estop import KeyStop
        from robot.body.runtime import PersistentArm
        from robot.senses.live import RobotFrames
        from robot.senses.perception import Eyes
        mock = config_mock(cfg)
        if not mock and confirm is not None and not confirm():
            raise RuntimeError("Not started: the arm needs your OK.")
        progress("Arm", "loading", "policy + motors + cameras + warm-up")
        runtime = make_runtime(cfg, quiet=progress is not _no_progress)
        closers.insert(0, runtime.close)
        t = runtime.timings
        progress("Arm", "ok", f"{t.get('total_load_s')} s - model {runtime.policy_name}"
                 + (" (MOCK arm)" if mock else ""))
        eyes = Eyes(cfg, vlm, frame_source=overhead_frame(cfg, runtime))

        def pills_in_bins():
            """The pills lying in the bins now: a fresh look at the newest picture (the arm is at rest,
            the bins are free) + the live scene. A pill the previous move just dropped is in the
            fresh look even before the live scene has settled (0.8 s)."""
            spots = []
            try:
                spots += eyes.find_spots(overhead_frame(cfg, runtime)())
            except Exception:  # noqa: BLE001
                log.exception("fresh look for the bin patch failed")
            live = getattr(eyes, "live", None)
            if live is not None:
                sc = live.scene(timeout=0.0)
                if sc.spots_known:
                    spots += sc.spots
            pad = int(eyes.map.radius()) + 6      # the pill + its shadow
            return [(s.x, s.y, s.r + pad) for s in spots if s.where.startswith("bin")]
        runtime.patch_regions = pills_in_bins

        def other_pills(target_hole: str):
            """Every pill that is NOT the target (other holes, on the table / holder top): the policy
            sees the empty table there, as in every recording (one pill on the table). Bins are
            handled by the bin patch. 7 Dec: grasps beside the pill with a full holder."""
            from robot.body.target import parse_spot
            img = overhead_frame(cfg, runtime)()
            holes, _, _ = eyes.measure(img)
            pad = int(0.45 * eyes.map.spacing())
            out = [(eyes.map.holes[h.name][0], eyes.map.holes[h.name][1], pad)
                   for h in holes if h.occupied and h.name != target_hole]
            target = parse_spot(target_hole)              # pick-from-anywhere: keep THAT pill visible
            for s in eyes.find_spots(img):
                if s.where.startswith("bin"):
                    continue
                if target is not None and (s.x - target[0]) ** 2 + (s.y - target[1]) ** 2 <= 25 ** 2:
                    continue
                out.append((s.x, s.y, s.r + int(eyes.map.radius()) + 6))
            return out
        runtime.patch_others = other_pills
        if not eyes.ready:
            raise FileNotFoundError("Scene not set up. Run:  python main.py setup-scene")
        arm = PersistentArm(cfg, runtime)
        live_on = True                     # the live scene is how the agent sees the table
        live_parts = (eyes, RobotFrames(cfg, runtime),
                      lambda: runtime.state.get("state") in ("moving", "estop", "needs_home"), runtime.status)
        key = str((cfg.get("runtime") or {}).get("estop_key", "esc"))

        def on_key(reason: str) -> None:
            fn = stop_holder.get("stop")
            (fn or runtime.estop)(reason)
        ks = KeyStop(key, on_key)
        why = ks.start()
        closers.insert(0, ks.stop)
        key_ok = not why
        if why:
            log.warning("Emergency stop key %s not available: %s", key, why)
    agent = Agent(cfg, eyes, arm, voice, llm, log_dir=resolve("logs"), sync=sync)
    closers.insert(0, agent.close)

    def stop_by_key(reason: str) -> None:
        agent.stop_now(reason)
    stop_holder["stop"] = stop_by_key
    agent.live = None
    agent.frames = live_parts[1] if live_parts is not None else None
    if live_parts is not None:
        progress("Live eyes", "loading", "")
        live_closers, agent.live = attach_live(cfg, agent, *live_parts, ears=ears, window=window)
        closers[:0] = live_closers
        progress("Live eyes", "ok", "detection running")
    agent.sim_table = sim_table
    agent.runtime = runtime
    try:
        from robot.senses.scene_vlm import SceneReader
        agent.scene_reader = SceneReader(cfg, vlm if getattr(vlm, "enabled", False) else None, eyes)
        agent.scene_reader.listeners.append(agent.on_scene_reading)
        if live_parts is not None:
            busy = live_parts[2]
            closers.insert(0, agent.scene_reader.start_auto(lambda: bool(busy()) or agent.busy))
    except Exception:  # noqa: BLE001
        log.exception("scene reader not available")
    agent.key_stop_active = key_ok
    agent.closers = closers
    agent.warmup = warm
    agent.models = (llm, vlm)
    return agent
