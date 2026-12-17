"""One robot session from start to close: load everything once, then take commands until the
person ends the session. The app window (robot/app/server.py) and the terminal
(robot/app/console.py) are two faces of this same object.

    app = RobotApp(cfg, sim=None)       # sim="red,blue,green,black" = no hardware
    app.load()                          # several parts in parallel; app.parts shows the progress
    app.say("put the red pill in bin 2")
    app.stop()                          # emergency stop, any time, any thread
    app.close()                         # arm home, torque off, everything shut down

Everything the robot hears, says and does is also kept in app.feed (the conversation view).
"""
from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Callable, Dict, List, Optional

from robot.app.assemble import WHISPER_HINT, Warmup, build_agent

log = logging.getLogger(__name__)

PARTS = ("Ollama servers", "Language model", "Vision model", "Voice", "Speech recognition", "Arm", "Live eyes")
DESCRIBE = {
    "Ollama servers": "one model server per GPU",
    "Language model": "understands what you say",
    "Vision model": "names colours the camera is unsure about",
    "Voice": "the robot's voice",
    "Speech recognition": "Whisper, always listening",
    "Arm": "policy loaded once, motors and cameras",
    "Live eyes": "pill detection on the live picture",
}


class Feed:
    """The conversation and the robot's notes, newest last (thread-safe)."""

    def __init__(self, keep: int = 400) -> None:
        self._items: deque = deque(maxlen=keep)
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.listeners: List[Callable[[Dict[str, Any]], None]] = []

    def add(self, who: str, text: str, **extra: Any) -> Dict[str, Any]:
        item = {"id": next(self._ids), "t": time.time(), "who": who, "text": str(text), **extra}
        with self._lock:
            self._items.append(item)
        for fn in list(self.listeners):
            try:
                fn(item)
            except Exception:  # noqa: BLE001
                log.exception("feed listener failed")
        return item

    def since(self, last_id: int = 0) -> List[Dict[str, Any]]:
        with self._lock:
            return [i for i in self._items if i["id"] > last_id]


class RobotApp:
    def __init__(self, cfg: Dict[str, Any], sim: Optional[str] = None, voice: bool = True, listen: bool = True,
                 window: bool = False) -> None:
        self.cfg, self.sim = cfg, sim
        self.voice_on, self.listen_on, self.window = bool(voice), bool(listen), bool(window)
        self.parts: "OrderedDict[str, Dict[str, Any]]" = OrderedDict(
            (p, {"name": p, "about": DESCRIBE[p], "status": "waiting", "detail": "", "t0": None, "s": None})
            for p in PARTS if (p != "Speech recognition" or self.listen_on))
        self.stage = "start"            # start | loading | ready | failed | closing | closed
        self.error = ""
        self.feed = Feed()
        self.agent = self.session = self.mouth = self.ears = self.whisper = None
        self.t_start = time.monotonic()
        self.t_ready: Optional[float] = None
        self.load_s: Optional[float] = None
        self._lock = threading.Lock()
        self._models: Optional[List[Dict[str, Any]]] = None     # trained arm models (start screen)
        self.model_notes: List[str] = []
        self._closed = threading.Event()
        self.ended = threading.Event()   # the person ended the session (goodbye, button, window closed)

    # ============================================================ models ===
    def models(self) -> List[Dict[str, Any]]:
        """Every trained arm model on this PC (robot/body/models.py), read once."""
        if self._models is None:
            try:
                from robot.body.models import list_models
                self._models = [m.brief() for m in list_models(self.cfg)]
            except Exception as exc:  # noqa: BLE001
                log.warning("could not list the models: %s", exc)
                self._models = []
        return self._models

    def choose_model(self, path: str) -> str:
        """Run this model in this session (config.yaml stays unchanged). '' = fine, else why not."""
        if not path or self.sim is not None:
            return ""
        if self.stage != "start":
            return "The model can only be chosen before the robot starts."
        from robot.body.models import find_model, session_settings
        info = find_model(self.cfg, path)
        if info is None:
            return f"No model in {path}"
        if not info.usable:
            return f"{info.label}: {info.why_not}"
        self.cfg["vla"]["policy_path"] = info.path
        self.model_notes = session_settings(self.cfg, info)
        log.info("model for this session: %s (%s)%s", info.path, info.inference,
                 "; " + "; ".join(self.model_notes) if self.model_notes else "")
        return ""

    # =========================================================== loading ===
    def progress(self, part: str, status: str, detail: str = "") -> None:
        with self._lock:
            p = self.parts.get(part)
            if p is None:
                p = self.parts[part] = {"name": part, "about": DESCRIBE.get(part, ""), "status": "waiting",
                                        "detail": "", "t0": None, "s": None}
            if status == "loading" and p["t0"] is None:
                p["t0"] = time.monotonic()
            if status in ("ok", "failed") and p["t0"] is not None:
                p["s"] = round(time.monotonic() - p["t0"], 1)
            p["status"], p["detail"] = status, detail or p["detail"]

    def load(self) -> bool:
        """Load every part (parallel where possible). True when the robot is ready."""
        from robot.brain.session import Session
        from robot.senses.ears import WhisperWorker
        from robot.senses.mouth import Mouth
        from robot.senses.speech import Silent, Voice
        self.stage, t0 = "loading", time.monotonic()
        warm = Warmup(self.progress)
        try:
            self.progress("Voice", "loading", "")
            voice = Voice(self.cfg) if self.voice_on else Silent()
            engine = voice.load()
            if self.voice_on:
                warm.run("Voice", voice.warm)
            else:
                self.progress("Voice", "ok", "off (text only)")
            self.voice_engine = engine
            self.mouth = Mouth(voice, on_start=self._spoken, on_end=self._spoken_end,
                               hold=lambda: bool(self.ears is not None and self.ears.active)).start()
            if self.listen_on:
                self.whisper = WhisperWorker(self.cfg, hint=WHISPER_HINT)
                warm.run("Speech recognition", self.whisper.start)
            self.agent = build_agent(self.cfg, self.mouth, self.sim, ears=lambda: self.ears, live_on=True,
                                     sync=False, warm=warm, progress=self.progress, window=self.window)
            self._wire_agent()
            warm.join()
            if self.listen_on and (self.whisper is None or self.whisper.device == "?"):
                self.progress("Speech recognition", "failed", warm.errors.get("Speech recognition", "did not start"))
            self.session = Session(self.cfg, self.agent).start()
            self.session.on_submit = self._submitted
            if self.listen_on and self.whisper is not None and self.whisper.device != "?":
                from robot.senses.ears import ListeningEars
                self.ears = ListeningEars(self.cfg, self.whisper, self._heard, is_talking=self.mouth.is_talking,
                                          robot_said=self.mouth.spoken_between, on_barge_in=self.mouth.interrupt,
                                          log_event=self.agent.log_event,
                                          on_false_barge_in=self.mouth.repeat_interrupted).start()
                if self.ears.ptt:
                    self.ears.on_not_pressed = lambda text: self.mouth.say(
                        "I heard you, but please hold the space bar or the Talk button while you talk.")
                    # push-to-talk: also a key held anywhere (the app's Space works when its window is
                    # in front; this one always)
                    from robot.body.estop import KeyHold
                    key = str((self.cfg.get("listen") or {}).get("ptt_key", "ctrl_r"))
                    kh = KeyHold(key, self.ears.press, self.ears.release)
                    why = kh.start()
                    self._ptt_key = kh if not why else None
                    if why:
                        log.warning("Push-to-talk key %s not available: %s", key, why)
                    self.agent.talk_hint = ("To talk: hold the space bar, the Talk button" +
                                            (" or the right Ctrl key" if not why and key == "ctrl_r" else "") +
                                            " while you speak. \"Stop\" works without it.")
        except Exception as exc:  # noqa: BLE001
            log.exception("loading failed")
            self.error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, (RuntimeError, FileNotFoundError)) \
                else str(exc)
            for p in self.parts.values():
                if p["status"] == "loading":
                    p["status"] = "failed"
            self.close(end=False)            # free what was loaded; the window keeps showing the error
            self.stage = "failed"
            return False
        self.load_s = round(time.monotonic() - t0, 1)
        self.t_ready = time.monotonic()
        self.stage = "ready"
        self.feed.add("event", f"Ready in {self.load_s} s. Everything is loaded.", kind="ready")
        self.agent.greet()
        for note in getattr(self.agent, "startup_notes", []):    # shown, not spoken (17 Dec)
            self.feed.add("event", note, kind="hint")
        threading.Thread(target=self._watch_goodbye, name="goodbye-watch", daemon=True).start()
        return True

    def _watch_goodbye(self) -> None:
        """'Goodbye' (spoken or typed) ends the session after the robot said goodbye."""
        while not self._closed.is_set():
            if self.session is not None and self.session.done.wait(0.5):
                self.mouth.wait_quiet(8)
                self.ended.set()
                return

    def _wire_agent(self) -> None:
        agent = self.agent
        hands_log = agent.hands.log_event

        def hands_event(kind: str, data: Dict[str, Any]) -> None:
            if hands_log is not None:
                hands_log(kind, data)
            self._arm_note(kind, data)
        agent.hands.log_event = hands_event
        if getattr(agent, "live", None) is not None:
            agent.live.add_listener(self._scene_note)

    # ============================================================ notes ====
    def _spoken(self, ticket: Any) -> None:
        if self.agent is not None:
            self.agent.last_said = ticket.text
        self.feed.add("robot", ticket.text, priority=ticket.priority)

    def _spoken_end(self, ticket: Any) -> None:
        if self.agent is not None and ticket.meta.get("latency"):
            began = ticket.t_audio if ticket.t_audio is not None else ticket.t_start
            self.agent.log_event("latency", {"turn": ticket.meta.get("turn"),
                                             "reply_start_s": round(began - ticket.meta["t_heard"], 2),
                                             "voice_synth_s": round(began - ticket.t_start, 2)})

    def _heard(self, h: Any) -> None:
        if self.session is not None:
            self.session.submit(h.text, "voice", h.t_end)

    def _submitted(self, text: str, source: str, result: str) -> None:
        self.feed.add("person", text, source=source, result=result)
        if result != "ignored" and self.agent is not None and self.agent.last_heard != text:
            self.agent.last_heard = text

    def _arm_note(self, kind: str, d: Dict[str, Any]) -> None:
        if kind == "step_done":
            out = d.get("outcome")
            what = f"{d.get('color') or 'pill'} pill, {d.get('hole')} hole → bin {d.get('bin')}"
            label = {"done": "done", "dropped?": "not seen in the bin", "missed": "missed", "estop": "stopped",
                     "skipped": "skipped", "arm_error": "arm problem"}.get(out, out)
            if out not in ("cancelled", "requeued"):
                self.feed.add("event", f"{what}: {label}", kind="step", outcome=out,
                              seconds=d.get("arm_s"))
        elif kind == "estop":
            self.feed.add("event", "Emergency stop", kind="estop")
        elif kind == "home":
            self.feed.add("event", "Back in the rest pose" if d.get("ok") else "Could not reach the rest pose",
                          kind="home")

    def _scene_note(self, ev: Any) -> None:
        if not getattr(ev, "by_robot", False):
            self.feed.add("event", ev.text()[0].upper() + ev.text()[1:], kind="scene")

    # ========================================================= commands ===
    def say(self, text: str) -> str:
        """A typed command (the same path as a spoken one)."""
        if self.session is None or not (text or "").strip():
            return "ignored"
        return self.session.submit(text, "keyboard")

    def stop(self, reason: str = "STOP button") -> None:
        if self.agent is not None:
            self.feed.add("person", "STOP", source="button", result="stop")
            self.agent.stop_now(reason)

    def control(self, action: str) -> None:
        """pause | resume | cancel | home (buttons in the app)."""
        if self.agent is None or action not in ("pause", "resume", "cancel", "home"):
            return
        words = {"pause": "Wait", "resume": "Continue", "cancel": "Cancel the rest", "home": "Go home"}
        self.feed.add("person", words[action], source="button", result=action)
        self.agent.quick(action, f"[button] {words[action].lower()}")

    def mute(self, on: bool) -> None:
        if self.ears is not None:
            self.ears.muted = bool(on)

    def talk(self, down: bool) -> None:
        """Push-to-talk from the app: the Talk button or the space bar went down / up."""
        if self.ears is not None:
            (self.ears.press if down else self.ears.release)()

    def sim_table(self, text: str) -> str:
        from robot.app.assemble import sim_command
        table = getattr(self.agent, "sim_table", None) if self.agent is not None else None
        if table is None:
            return "Only in the simulation."
        return sim_command(table, text if text.startswith("!") else "!" + text, list(self.cfg["scene"]["holes"]))

    # ============================================================ state ====
    def layout(self) -> Dict[str, Any]:
        """Where the holes and bins are in the overhead picture (for the app's drawing)."""
        eyes = getattr(self.agent, "eyes", None) if self.agent is not None else None
        m = getattr(eyes, "map", None)
        if m is None or not getattr(m, "holes", None):
            return {"holes": {}, "bins": {}, "radius": 0, "size": [640, 480]}
        size = [640, 480]
        frames = getattr(self.agent, "frames", None)
        try:
            img = frames.get("overhead") if frames is not None else None
            if img is not None:
                size = [int(img.shape[1]), int(img.shape[0])]
        except Exception:  # noqa: BLE001
            pass
        area: List[List[int]] = []
        try:
            area = eyes.search_outline((size[1], size[0])) if hasattr(eyes, "search_outline") else []
        except Exception:  # noqa: BLE001
            pass
        return {"holes": {k: [int(v[0]), int(v[1])] for k, v in m.holes.items()},
                "bins": {str(k): [int(x) for x in v] for k, v in m.bins.items()},
                "radius": int(m.radius()), "size": size, "area": area}

    def state(self) -> Dict[str, Any]:
        with self._lock:
            parts = [{k: v for k, v in p.items() if k != "t0"} for p in self.parts.values()]
            for p, src in zip(parts, self.parts.values()):
                if src["status"] == "loading" and src["t0"] is not None:
                    p["s"] = round(time.monotonic() - src["t0"], 1)
        out: Dict[str, Any] = {"stage": self.stage, "error": self.error, "parts": parts, "load_s": self.load_s,
                               "sim": self.sim is not None, "uptime_s": round(time.monotonic() - self.t_start),
                               "ready_for_s": round(time.monotonic() - self.t_ready) if self.t_ready else None}
        agent = self.agent
        if self.stage == "start":
            out["models"] = [] if self.sim is not None else self.models()
        if agent is None or self.stage not in ("ready", "closing"):
            return out
        rt = getattr(agent, "runtime", None)
        out["model"] = (rt.policy_name if rt is not None else "simulation (no arm)")
        if rt is not None:
            from robot.body.models import NAMES
            out["model_kind"] = f"{NAMES.get(rt.policy_type, rt.policy_type)}, {rt.inference_kind}"

        out["mock"] = bool(rt is not None and getattr(rt, "mock", False))
        out["layout_v"] = int(getattr(getattr(agent, "eyes", None), "map_version", 0) or 0)   # map moved: redraw
        out["key_stop"] = bool(getattr(agent, "key_stop_active", False))
        ears = self.ears
        out["mic"] = {"available": ears is not None, "muted": bool(ears and ears.muted),
                      "ptt": bool(ears and ears.ptt), "open": bool(ears and ears.is_open()),
                      "hearing": bool(ears and ears.active), "level": round(float(getattr(ears, "level", 0.0)), 4),
                      "error": getattr(ears, "error", "") if ears else
                      ("" if not self.listen_on else "speech recognition not available")}
        out["speaking"] = self.mouth.current() if self.mouth is not None else None
        out["thinking"] = bool(agent.busy)
        snap = agent.hands.snapshot()
        arm = snap.get("arm") or {}
        brief = lambda s: None if not s else {"hole": s["hole"], "bin": s["bin"], "color": s.get("color")}  # noqa: E731
        try:
            out["plan"] = agent.plan_overlay()          # the pills it is about to take + why
        except Exception:  # noqa: BLE001
            log.exception("plan overlay failed")
        out["arm"] = {"state": "stopped" if snap["stopped"] else (arm.get("state") or "idle"),
                      "held": arm.get("held") or "",
                      "phase": arm.get("phase") or "", "target": arm.get("target") or "",
                      "paused": snap["paused"], "needs_home": bool(snap["stopped"])}
        out["queue"] = {"active": brief(snap["active"]), "pending": [brief(p) for p in snap["pending"]]}
        live = getattr(agent, "live", None)
        holes: List[Dict[str, Any]] = []
        spots: List[Any] = []
        unsure: set = set()
        known = False
        try:
            scene = live.scene(timeout=0.0) if live is not None else agent.eyes.look(use_vlm=False)
            for h in scene.holes:
                holes.append({"name": h.name, "occupied": bool(h.occupied), "color": h.color if h.occupied else None,
                              "uncertain": bool(h.uncertain)})
            spots, known = list(getattr(scene, "spots", [])), bool(getattr(scene, "spots_known", False))
            reader = getattr(agent, "scene_reader", None)
            if reader is not None and hasattr(reader, "rejected"):
                spots = [sp for sp in spots if not reader.rejected(sp)]   # 17 Dec: VLM said "not a pill"
                unsure = {id(sp) for sp in spots if not reader.confirmed(sp)}   # not checked yet
        except Exception:  # noqa: BLE001
            pass
        moved: Dict[str, int] = {}
        bins: Dict[str, Dict[str, Any]] = {}
        for r in list(agent.hands.history):
            if r.get("outcome") in ("done", "dropped?"):
                moved[str(r["bin"])] = moved.get(str(r["bin"]), 0) + 1
                if not known:                      # no whole-table search: show what the arm put there
                    bins.setdefault(str(r["bin"]), {"seen": [], "moved": 0})["seen"].append(r.get("color") or "pill")
        for sp in spots:
            if sp.where.startswith("bin "):
                # 17 Dec: a find the VLM has not checked yet is shown grey ("checking"), not as a pill
                b = bins.setdefault(sp.where[4:], {"seen": [], "moved": 0})
                b.setdefault("unsure", []).append(sp.color) if id(sp) in unsure else b["seen"].append(sp.color)
        for b, n in moved.items():
            bins.setdefault(b, {"seen": [], "moved": 0})["moved"] = n
        loose = [{"color": sp.color, "place": ("lying " if sp.pose == "lying" else "") + sp.place(),
                  "unsure": id(sp) in unsure}
                 for sp in spots if sp.where == "table" or getattr(sp, "detail", "") == "bin edge"]
        reading = getattr(getattr(agent, "scene_reader", None), "latest", None)
        if reading is not None and time.time() - reading.t < 90:
            # the VLM-checked reading: false finds removed, pills off the board (the floor) added
            loose = [{"color": t.color, "place": ("lying " if t.pose == "lying" else "") + t.where,
                      "checked": t.checked}
                     for t in reading.elsewhere() if t.on not in ("bin 1", "bin 2", "bin 3")]
        out["table"] = {"holes": holes, "bins": bins, "n_bins": int(self.cfg["scene"]["bins"]),
                        "loose": loose,
                        "spots": [{"x": sp.x, "y": sp.y, "r": sp.r, "color": sp.color, "where": sp.where,
                                   "unsure": id(sp) in unsure} for sp in spots],
                        "whole_table": known, "eyes": live.status() if live is not None else {}}
        done = [r for r in agent.hands.history if r.get("outcome") not in ("cancelled", "requeued")]
        out["stats"] = {"moves": len(done), "done": sum(1 for r in done if r.get("outcome") == "done")}
        if rt is not None:
            try:
                out["health"] = rt.health()
            except Exception:  # noqa: BLE001
                pass
        return out

    def frame(self, kind: str = "overhead"):
        """The newest camera picture (BGR) or None."""
        frames = getattr(self.agent, "frames", None) if self.agent is not None else None
        if frames is None:
            return None
        try:
            return frames.get(kind)
        except Exception:  # noqa: BLE001
            return None

    # ============================================================ close ====
    def close(self, end: bool = True) -> None:
        """End the session: stop listening, finish speaking, arm home, torque off, models off."""
        if self._closed.is_set():
            if end:
                self.ended.set()
            return
        self._closed.set()
        self.stage = "closing"
        if getattr(self, "_ptt_key", None) is not None:
            self._ptt_key.stop()
        if self.ears is not None:
            self.ears.stop()
        if self.session is not None:
            self.session.close()
        if self.whisper is not None:
            self.whisper.stop()
        if self.mouth is not None:
            self.mouth.stop(wait_s=4)
        for close in getattr(self.agent, "closers", []) if self.agent is not None else []:
            try:
                close()
            except Exception as exc:  # noqa: BLE001
                log.warning("while closing: %s", exc)
        self.stage = "closed"
        if end:
            self.ended.set()
