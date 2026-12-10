"""The brain (Phase 4): understands every sentence, plans, and hands the plan to the hands.

8 Dec - understanding v2 (agent.understanding: reasoner, the default): after the fixed safety
and control paths (stop, yes/no to a proposal, continue, prompt injection), every sentence goes to
robot/brain/reasoner.py: a world model with pill ids -> the LLM thinks, then plans moves of pill
ids (or answers / asks / proposes / looks again) -> hard checks + an independent second reading
-> the hands. No fixed-code rules about what sentences mean.

    understand --> reason (world model, think, plan, check) --> queue / answer / ask / control

The older path (agent.understanding: legacy, kept to compare in the evaluation):

    understand --> plan (LLM) --> check (validator) --+--> apply
        |             |  ^             |              |
        |             |  +-- repair <--+ (problems,   |
        |             |      (once)      first time)  |
        +--> rules --> look --> decide --> act  (fallback: Ollama not running)

  plan   : the LLM gets the STATE (live scene, what the arm does, the waiting steps, the
           recent conversation) and answers with one JSON object (robot/brain/planner.py)
  check  : the deterministic validator (safety only); a bad plan goes back to the LLM once
  apply  : queue the steps (robot/body/hands.py runs them in their own thread), or answer,
           ask, cancel, pause, resume, stop, go home
  rules  : the Phase 1-3 rule reader, only when the LLM is not available

The brain never waits for the arm: the hands report by themselves. In `sync` mode (tests,
the old one-sentence-at-a-time use) handle() waits until the hands are idle again.
Every turn is one JSON line in logs/session_*.jsonl (the explainability record).
"""
from __future__ import annotations

import collections
import itertools
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from robot.body.hands import Hands, still_holds
from robot.brain.language import Item, Parsed, combine, parse
from robot.senses.mouth import Mouth, say_safety
from robot.senses.perception import Hole, Scene, _join
from robot.brain.scene_talk import (answer_correction, answer_question, colours_said, is_correction,
                                    is_scene_question, matches_place, place_said)
from robot.brain.scene_talk import _place_words as place_words
from robot.brain.reasoner import Decision, Reasoner, World, world_from_view
from robot.brain.planner import (Plan, View, ask_llm, check_action, check_plan, check_promise, guard, json_dump,
                                 check_denial, delegates, holes_named, negation_only, normalise_plan,
                                 said_counts, said_counts_by_bin,
                                 outside_problem, repair_message,
                                 scene_words, speed_note,
                                 system_prompt, user_message)

log = logging.getLogger(__name__)

_AGAIN = re.compile(r"\b(?:try (?:it |that |this )?again|again|one more time|once more|retry|do (?:it|that) again|"
                    r"go ahead|sure|please do|yes please)\b")

def _answer_bin(text: str, n_bins: int) -> Optional[int]:
    """A short answer that names a bin: '2', 'bin 2', 'no, bin two', 'the second one' -> 2."""
    t = normalise_text(text)
    if len(t.split()) > 6:
        return None
    m = re.search(r"\b(?:bin|box|number)\s*(\d|one|two|three)\b|^(?:no\s+|in\s+|into\s+)*(\d|one|two|three)$"
                  r"|\bthe\s+(first|second|third)\b", t)
    if not m:
        return None
    w = next(g for g in m.groups() if g)
    b = {"one": 1, "two": 2, "three": 3, "first": 1, "second": 2, "third": 3}.get(w) or (int(w) if w.isdigit() else None)
    return b if b is not None and 1 <= b <= n_bins else None


_ACK = re.compile(r"^(?:yes|yeah|yep|sure|ok|okay|alright|all right|fine|good|great|cool|perfect|nice|"
                  r"thanks|thank you|well done|good job)(?:\s+(?:please|thanks|thank you|robot))?$")

# 8 Dec robot test: after "Shall I put the red pill in bin 1?" the person said "So do that.",
# "Complete the task.", "then do the needful", "just do it, do not ask me anything" - each went to
# the LLM as a NEW request and got the same proposal again (or "anything you want me to move?").
# With a proposal open, these mean yes.
_GO = re.compile(r"^(?:(?:so|then|and|ok|okay|yes|yeah|yep|sure|please|now|just|alright|all right|right|"
                 r"well|fine)\s+)*(?:(?:please\s+)?(?:do|complete|finish|execute|perform|carry out)\s+"
                 r"(?:it|that|this|so|the (?:task|work|job|needful|move|plan)|what (?:i|you) (?:said|asked))|"
                 r"go ahead|go for it|proceed|make it so|let s do it|let s go|yes please|please do|do it now)\b")
_CONTINUE = re.compile(r"^(?:ok(?:ay)?\s+|and\s+|then\s+|so\s+|now\s+|please\s+|yes\s+|yeah\s+)*(?:continue|go on|"
                       r"carry on|resume|keep going|finish|do the rest|complete)(?:\s+(?:with\s+)?(?:the|your|my|our|that)"
                       r"(?:\s+(?:previous|last|old|same|current|remaining|unfinished|interrupted))?\s+(?:action|task|"
                       r"work|job|rest|move|moves|plan|steps?|one|thing|command|request))?(?:\s+please)?\s*$")


_SEE = re.compile(r"\b(?:what (?:do|can) you see|what (?:is|s) (?:there|on the table|in the (?:holder|bins?))|"
                  r"what do we have|describe (?:the )?(?:table|scene|holder)|look at the table|"
                  r"what (?:is|s) where|where are the pills|which pills (?:are|do you see)|tell me what you see)\b")
_CAPS = re.compile(r"\b(?:what (?:can|could) you do|what you can do|what are you able to do|what do you do|how can you help|"
                   r"what (?:are )?your (?:skills|abilities)|help me understand you|what can i ask)\b")


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())).strip()


class Turn(TypedDict, total=False):
    """Everything known about the current turn. Passed from step to step."""
    text: str
    said: List[str]
    trace: Dict[str, Any]
    go_on: bool
    next: str
    intent: str
    items: List[Any]
    scene: Any
    steps: List[Dict[str, Any]]
    plan: Any
    view: Any
    user_msg: str
    spoken: str
    repaired: bool
    epoch: int
    turn: int
    t_heard: float
    tasks: List[int]


class _HandsVoice:
    """What the hands say also goes into the conversation memory and the live window."""

    def __init__(self, agent: "Agent") -> None:
        self.agent = agent

    def say(self, text: str) -> None:
        self.agent._remember("robot", text)
        self.agent.last_said = text
        self.agent.voice.say(text)

    def say_now(self, text: str) -> None:
        self.agent._remember("robot", text)
        self.agent.last_said = text
        say_safety(self.agent.voice, text)


class Agent:
    def __init__(self, cfg: Dict[str, Any], eyes: Any, arm: Any, voice: Any,
                 llm: Any = None, log_dir: Optional[Path] = None, sync: bool = True,
                 hands: Optional[Hands] = None) -> None:
        self.cfg, self.eyes, self.arm, self.voice, self.llm = cfg, eyes, arm, voice, llm
        if hasattr(eyes, "vlm_paused") and callable(getattr(arm, "busy", None)):
            eyes.vlm_paused = arm.busy          # no VLM while the arm moves (it shares the VLA's GPU)
        self.holes = [h.lower() for h in cfg["scene"]["holes"]]
        self.n_bins = int(cfg["scene"]["bins"])
        self.n_holes = len(self.holes)
        self.opts = cfg.get("agent", {})
        self.sync = sync
        self.pending: Optional[Dict[str, Any]] = None     # an open question to the user
        self.question = ""                                 # LLM mode: the robot's open question
        # "which one?" asked about a plan that was complete otherwise: the plan is kept, so the
        # answer ("your choice", "the bottom left one") completes the WHOLE request (3 Dec)
        self.which_pending: Optional[Dict[str, Any]] = None
        self.dialog: List[str] = []                        # the person's sentences of the open dialogue
        self.history: collections.deque = collections.deque(
            maxlen=2 * int(self.opts.get("history_turns", 4)))
        self.last_why = ""
        self.last_move = ""
        self.scene_reader: Any = None                      # robot/senses/scene_vlm.py (whole scene + VLM)
        self.told_scene: Optional[tuple] = None            # the table as the person was last told it
        self.told_at = 0.0
        self._told_far: set = set()
        self.after_home: Optional[Dict[str, Any]] = None   # a request made while the arm was stopped                        # pills off the table already mentioned
        self.last_bin: Optional[int] = None                # bin of the last move ("now the blue one")
        self.busy = False                                  # True while a sentence is handled
        self.last_heard = ""
        self.last_said = ""
        self.typing = False
        self.log_file = None
        self._log_lock = threading.Lock()
        self._turns = itertools.count(1)
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            self.log_file = log_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        self.hands = hands or Hands(cfg, eyes, arm, _HandsVoice(self), log_event=self.log_event)
        self.hands.on_step_done = self._on_step_done
        self.hands.on_gave_up = self._offer_retry
        self.hands.start()
        self.system = system_prompt(self.holes, self.n_bins)
        # 8 Dec: understanding v2 (robot/brain/reasoner.py) - the LLM reasons over a world model;
        # "legacy" = the 7 Dec planner with its fixed sentence rules (kept for the evaluation)
        self.understanding = str(self.opts.get("understanding", "reasoner")).lower()
        self._fillers = itertools.cycle(["Let me think.", "One moment.", "Let me see."])
        self.reasoner = Reasoner(llm, self.n_bins, picks_anywhere=bool(getattr(arm, "picks_anywhere", False)),
                                 self_check=bool(self.opts.get("self_check", True))) if llm is not None else None
        self.stream = isinstance(voice, Mouth) and bool(self.opts.get("stream_replies", True))
        self.graph = self._build_graph()

    # ============================================================ public ===
    def use_llm(self) -> bool:
        return self.llm is not None and bool(getattr(self.llm, "enabled", True))

    def handle(self, text: str, t_heard: Optional[float] = None, epoch: Optional[int] = None) -> bool:
        """Process one sentence. Returns False when the session should end."""
        state: Dict[str, Any] = {"text": (text or "").strip(), "said": [], "trace": {}, "go_on": True,
                                 "turn": next(self._turns), "tasks": [],
                                 "t_heard": t_heard if t_heard is not None else time.monotonic(),
                                 "epoch": self.hands.stop_epoch if epoch is None else epoch}
        self.last_heard = state["text"]
        if state["text"]:
            self._remember("person", state["text"])
        t0 = time.monotonic()
        self.busy = True
        try:
            state = self.graph(state)
        finally:
            self.busy = False
        state["trace"]["seconds"] = round(time.monotonic() - t0, 2)
        if self.sync and state["tasks"]:
            self.hands.wait_idle()
            state["trace"]["results"] = [
                {k: r.get(k) for k in ("hole", "color", "bin", "outcome", "bin_px", "attempts") if k in r}
                for tid in state["tasks"] for r in self.hands.tasks[tid]["results"]]
        self._log(state)
        return bool(state["go_on"])

    def quick(self, kind: str, text: str, t_heard: Optional[float] = None) -> None:
        """stop / pause / resume, called by the session at once (any thread, no LLM)."""
        state: Dict[str, Any] = {"text": text, "said": [], "trace": {"quick": kind}, "go_on": True,
                                 "turn": next(self._turns), "tasks": [],
                                 "t_heard": time.monotonic() if t_heard is None else t_heard,
                                 "epoch": self.hands.stop_epoch}
        self.last_heard = text
        self._remember("person", text)
        t0 = time.monotonic()
        self._control(state, kind)
        state["trace"]["ms"] = round((time.monotonic() - t0) * 1000, 1)
        self._log(state)

    def greet(self) -> None:
        """Hello + what is on the table (once; later only changes are told) + an offer."""
        seen = ""
        reading = None
        live = getattr(self.eyes, "live", None)
        if live is not None and hasattr(live, "ready"):
            # 8 Dec robot test: "I don't see any pills on the table. Shall I sort them by colour ...?"
            # The hello came before the live eyes had a settled picture (the first camera frames can
            # be dark). Wait until every hole has a calm state (normally ~1 s; at most greet_wait_s).
            t_end = time.monotonic() + float(self.opts.get("greet_wait_s", 8.0))
            while time.monotonic() < t_end:
                try:
                    if live.ready() and live.last_frame() is not None:
                        break
                except Exception:  # noqa: BLE001
                    break
                time.sleep(0.1)
        if self.scene_reader is not None:
            try:
                # OpenCV only: the hello is not kept waiting; the VLM checks the finds right after
                # (scene auto-read) and the robot mentions pills it finds off the table by itself
                reading = self.scene_reader.read(use_vlm=False)
                from robot.senses.scene_vlm import describe
                seen = describe(reading)
                if not reading.things:
                    seen = ""                      # nothing found: let the holder check below decide
            except Exception:  # noqa: BLE001
                log.exception("scene reading for the greeting failed")
        if not seen:
            try:
                seen = (live.scene(timeout=3.0) if live is not None else self.eyes.look(use_vlm=False)).describe()
            except Exception:  # noqa: BLE001
                pass
        text = "Hello, I'm ready." + (f" {seen}" if seen else "") + " " + self._offer(reading)
        align = getattr(self.eyes, "align_info", {}) or {}
        if align and not align.get("ok", True):
            # the camera's view moved more than the eyes can correct by themselves
            text += (" Careful: my camera picture does not match my table setup any more, so I may "
                     "misread the holes. Please run setup-scene.")
        hint = getattr(self, "talk_hint", "")
        if hint:
            text += " " + hint                            # push-to-talk: once, at the start
        self.last_said = text
        self._remember("robot", text)
        if seen:
            self.tell_scene(text)
        self.voice.say(text)

    def on_scene_reading(self, reading: Any) -> None:
        """A new VLM-checked reading: mention a pill found OFF the table (the floor) once, when quiet."""
        found = {(t.color, t.where) for t in reading.things if t.on == "floor"}
        new = found - self._told_far
        if not new or self.busy or self.hands.busy():
            return
        self._told_far |= new
        color, where = sorted(new)[0]
        text = f"By the way, I also see a {color} pill {where}."
        self.last_said = text
        self._remember("robot", text)
        self.log_event("scene_note", {"said": text})
        self.voice.say(text)

    def _capabilities(self) -> str:
        """An honest answer to "what can you do?" that fits the model the arm runs."""
        picks = "from anywhere on the table" if getattr(self.arm, "picks_anywhere", False) \
            else "standing in the holder"
        return ("I move pills " + picks + " into a bin, one at a time. Just tell me what you want, "
                "like: sort them by colour, or put a red one in bin 2. I can see pills anywhere on the "
                "table, in the bins and on the floor, and I remember what you asked today. "
                "Say stop at any time and I stop at once.")

    def _offer(self, reading: Any = None) -> str:
        """A useful next step for what lies on the table (the robot thinks ahead)."""
        try:
            v = self._view()
        except Exception:  # noqa: BLE001
            return "What should I do?"
        free = [h for h in v.holes if v.has_pill(h)]
        colors = sorted({v.color(h) for h in free if v.color(h)})
        if not free:
            if v.outside:
                return "Put a pill into the holder and tell me where it should go."
            return "Put pills into the holder, then tell me what to do."
        if len(colors) > 1 and len(colors) <= v.n_bins and len(colors) == len({v.color(h) for h in free}):
            steps = self._propose(v, "sort them by colour", "bin")
            if steps:
                # "yes" sorts them; anything else is a new request (the offer is simply dropped)
                self.pending = {"kind": "confirm", "llm": True, "steps": steps, "mode": "add",
                                "text": "sort them by colour"}
                self.question = "Shall I sort them by colour?"
                return "Shall I sort them by colour, " + self._proposal(steps) + "?"
            return "What should I do with them?"
        return "What should I do with " + ("it?" if len(free) == 1 else "them?")

    def stop_now(self, reason: str = "stop") -> None:
        """Emergency stop from a key or the app's STOP button (any thread, no LLM)."""
        was = self.hands.busy()
        self.hands.stop_now(reason)
        text = "I stopped." if was else "I am not moving."
        self.last_said = text
        self._remember("robot", text)
        say_safety(self.voice, text)

    def close(self) -> None:
        self.hands.close()

    def log_event(self, kind: str, data: Dict[str, Any]) -> None:
        """Something that was not a user sentence (scene change, queue change, arm event) -> log."""
        if self.log_file is None:
            return
        entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "t": round(time.monotonic(), 3),
                 "event": kind, **data}
        try:
            with self._log_lock, open(self.log_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:
            log.warning("Could not write the log (%s).", exc)

    # ============================================================= graph ===
    def _build_graph(self):
        """LangGraph if it is installed, otherwise the same steps in plain Python."""
        steps = {"rules": self._rules, "look": self._look, "decide": self._decide, "act": self._act,
                 "plan": self._plan, "check": self._check, "apply": self._apply, "reason": self._reason}
        try:
            from langgraph.graph import END, StateGraph
            g = StateGraph(Turn)
            # node names "do_<step>": older LangGraph (0.2.x, env gpu) refuses a node named like a
            # state key ("plan"). The steps still return the plain step name in state["next"].
            g.add_node("do_understand", self._understand)
            for name, fn in steps.items():
                g.add_node(f"do_{name}", fn)
            g.set_entry_point("do_understand")
            ways = {**{name: f"do_{name}" for name in steps}, "end": END}
            for name in ("understand", *steps):
                g.add_conditional_edges(f"do_{name}", lambda s: s["next"], ways)
            app = g.compile()
            self.engine = "langgraph"
            return lambda state: app.invoke(state, {"recursion_limit": 40})
        except Exception as exc:  # noqa: BLE001
            log.info("LangGraph not used (%s) - running the same steps directly.", exc)
            self.engine = "plain"

            def run(state: Dict[str, Any]) -> Dict[str, Any]:
                state = self._understand(state)
                while state["next"] != "end":
                    state = steps[state["next"]](state)
                return state
            return run

    def _remember(self, who: str, text: str) -> None:
        if text:
            self.history.append((who, text))

    def _say(self, state: Dict[str, Any], text: str) -> None:
        if not text:
            return
        state["said"].append(text)
        self.last_said = text
        self._remember("robot", text)
        if isinstance(self.voice, Mouth):
            meta = {}
            if len(state["said"]) == 1:          # the first sentence of the reply: measure the latency
                meta = {"turn": state["turn"], "t_heard": state["t_heard"], "latency": True}
            self.voice.say(text, meta=meta)
        else:
            self.voice.say(text)

    def _say_safety(self, state: Dict[str, Any], text: str) -> None:
        state["said"].append(text)
        self.last_said = text
        self._remember("robot", text)
        say_safety(self.voice, text)

    # ------------------------------------------------------- 1 understand --
    def _understand(self, state: Dict[str, Any]) -> Dict[str, Any]:
        text = state["text"]
        state["next"] = "end"
        if not text:
            self._say(state, "I did not hear anything. Please say it again.")
            return state
        p = parse(text)
        state["trace"]["rules"] = [i.brief() for i in p.items]
        if self.pending and self.pending.get("llm"):
            # LLM mode: the robot asked "Should I move it?" / "Shall I try again?" -> yes / no decides
            kind = self.pending["kind"]
            again = kind == "retry" and _AGAIN.search(normalise_text(text)) is not None
            other_bin = _answer_bin(text, self.n_bins) if kind == "confirm" else None
            if other_bin is not None and len({s["bin"] for s in self.pending["steps"]}) == 1:
                # "Shall I put it in bin 1?" -> "2" / "no, bin 2" / "the second one": that bin
                pend, self.pending = self.pending, None
                self.question, self.dialog = "", []
                state["trace"]["confirmed"] = f"{kind}, bin {other_bin}"
                self._queue(state, [{**s, "bin": other_bin} for s in pend["steps"]], pend["mode"], pend["text"])
                return state
            if (p.yes or again or _GO.match(normalise_text(text))) and not p.no:
                pend, self.pending = self.pending, None
                self.question, self.dialog = "", []
                state["trace"]["confirmed"] = kind
                problem = None
                try:
                    problem = self.arm.ready()
                except Exception:  # noqa: BLE001
                    pass
                self._queue(state, pend["steps"], pend["mode"], pend["text"],
                            reason=pend.get("reason", ""), why=pend.get("why", ""))   # stopped: remembered there
                return state
            if p.no and is_correction(text) is not None and len(normalise_text(text).split()) > 2:
                # "No, there are 3 blue pills." answers what the robot SAW, not its offer
                self.pending, self.question, self.dialog = None, "", []
                p = parse("")
            short = len(normalise_text(text).split()) <= 3
            if (p.no or p.cancel) and (short or self.understanding != "reasoner"):
                self.pending = None
                self.question, self.dialog = "", []
                self._say(state, "Okay, I will not do that.")
                return state
            # something else ("no, the red ones into bin 2", "what was the task?"): the reasoner sees
            # the proposal and the sentence together. 8 Dec: a question in between ("What was the
            # task?") closed the offer, and the "Yeah, please." after the answer did nothing. With the
            # reasoner the offer stays open until it is answered or replaced (see _carry_out).
            state["proposal"] = self.question
            if self.understanding != "reasoner" or not self.use_llm():
                self.pending = None
        blocked = guard(text)                            # fixed code, before any LLM (planner.guard)
        if blocked is not None:
            state["trace"]["guard"] = blocked[0]
            self._say(state, blocked[1])
            return state
        if getattr(self.hands, "interrupted", None) and _CONTINUE.match(normalise_text(text)):
            # "Then continue the action." after a stop (3 Dec: the LLM asked about a bin instead)
            state["trace"]["guard"] = "continue after stop"
            self._control(state, "resume")
            return state
        t_norm = normalise_text(text)
        if self.understanding == "reasoner" and self.use_llm() and self.reasoner is not None:
            if p.bye and len(t_norm.split()) <= 6 and not p.items:
                # 8 Dec: "Bye." got "Goodbye! If you need anything else..." and the session went on
                state["trace"]["guard"] = "goodbye"
                self._say(state, "Goodbye. It was nice working with you.")
                state["go_on"] = False
                return state
            if _ACK.match(t_norm) and not self.question and not self.pending:
                state["trace"]["guard"] = "acknowledgement"
                self._say(state, "You're welcome." if re.search(r"\bthank", t_norm) else "Okay.")
                return state
            note = speed_note(text)                      # speed / safety: never changed by talking
            if note is not None:
                state["trace"]["guard"] = "speed / safety change"
                self._say(state, note)
                if not any(i.color or i.where or i.all for i in p.items):
                    return state
            state["next"] = "reason"
            return state
        if _CAPS.search(t_norm) and not parse(text).items:
            # "What can you do?" (7 Dec: the LLM answered "Which pill should I move next?")
            state["trace"]["guard"] = "capabilities"
            self._say(state, self._capabilities())
            return state
        if _SEE.search(t_norm) and self.scene_reader is not None and not parse(text).items:
            # "What do you see?": a fresh look at the WHOLE table (OpenCV + the VLM's check)
            state["trace"]["guard"] = "describe"
            try:
                from robot.senses.scene_vlm import describe
                reading = self.scene_reader.read(use_vlm=not self.hands.busy())
                said = describe(reading)
                if reading.others:
                    said += " I also see " + _join(reading.others[:2]) + ", but no pill there."
                state["trace"]["scene_reading"] = {"pills": [t.words() for t in reading.things],
                                                   "others": reading.others, "s": reading.seconds}
            except Exception:  # noqa: BLE001
                log.exception("describe failed")
                said = ""
            if said:
                self._say(state, said)
                self.tell_scene(said)
                return state
        corr = is_correction(text) if not parse(text).items or not parse(text).items[0].bin else None
        if corr is not None and (self.told_scene is not None or self.scene_reader is not None):
            # "No, there are total 3 blue pills." - the person corrects what the robot saw: look again
            # carefully (VLM too) and answer honestly (7 Dec: it planned a move instead)
            state["trace"]["guard"] = "correction: look again"
            reading = self._reading(fresh=True)
            said = answer_correction(corr[0], corr[1], reading, place_said(text))
            self.question, self.dialog = "", []
            self._say(state, said)
            self.tell_scene(said)
            return state
        if is_scene_question(text):
            reading = self._reading(fresh=False)
            said = answer_question(text, reading)
            if said:
                # facts about the table: from the robot's own eyes, not the LLM (7 Dec: wrong counts)
                state["trace"]["guard"] = "scene question"
                state["trace"]["scene_reading"] = [t.words() for t in reading.things] if reading else []
                self._say(state, said)
                return state
        if _ACK.match(normalise_text(text)) and not self.question and not self.pending:
            # "Sure." / "Okay." / "Thanks." with nothing open: just acknowledge (3 Dec: "Sure." while the
            # arm moved went to the LLM, which re-planned the waiting pill)
            state["trace"]["guard"] = "acknowledgement"
            self._say(state, "You're welcome." if re.search(r"\bthank", normalise_text(text)) else "Okay.")
            return state
        neg = negation_only(text, self.holes)            # "don't put the top left pill ..." (C4)
        if neg is not None and not self._queued(neg[0], neg[1]):
            state["trace"]["guard"] = "don't move"
            self.question, self.dialog = "", []
            self._say(state, neg[2])
            return state
        note = speed_note(text)                          # speed / safety changes: never by talking
        if note is not None:
            state["trace"]["guard"] = "speed / safety change"
            self._say(state, note)
            if not any(i.color or i.where or i.all for i in p.items):
                return state                             # nothing else asked: done
        state["next"] = "plan" if self.use_llm() else "rules"
        return state

    # ===================================================== reasoner path ===
    def _world(self, view: View, reading: Any = None, proposal: str = "") -> World:
        """The world model for the reasoner: every pill with an id, place, and whether it can be picked."""
        from robot.body.target import spot_label
        reach = None
        try:
            area = self.eyes._spot_masks((480, 640))["area"]
            reach = lambda x, y: bool(area[min(479, max(0, y)), min(639, max(0, x))])   # noqa: E731
        except Exception:  # noqa: BLE001
            pass
        w = world_from_view(view, reading, picks_anywhere=bool(getattr(self.arm, "picks_anywhere", False)),
                            reachable=reach, spot_label=spot_label)
        w.memory = self._session_notes()
        w.proposal = proposal
        return w

    def _pointed(self, t_heard: Optional[float], world: World) -> str:
        """What the person pointed at with a finger while speaking (the live eyes keep ~10 s of it):
        'P3 (the blue pill in the bottom right hole)' / 'bin 2' / ''."""
        live = getattr(self, "live", None)
        if live is None or not hasattr(live, "pointed_between"):
            return ""
        t1 = time.monotonic() if t_heard is None else float(t_heard)
        window = float((self.cfg.get("hands") or {}).get("point_window_s", 8.0))
        try:
            hit = live.pointed_between(t1 - window, t1 + 0.5)
        except Exception:  # noqa: BLE001
            return ""
        if hit is None:
            return ""
        key, x, y = hit
        if key.startswith("bin "):
            return key
        o = world.by_target(key) if not key.startswith("spot:") else None
        if o is None and x >= 0:
            near = [(abs(p.x - x) + abs(p.y - y), p) for p in world.objs if p.x >= 0]
            near.sort(key=lambda t: t[0])
            o = near[0][1] if near and near[0][0] <= 30 else None
        return f"{o.id} (the {o.color} pill {o.where})" if o is not None else ""

    def plan_overlay(self) -> Dict[str, Any]:
        """What the app and the live window draw: the pills the robot is about to take (numbered,
        with the bin each goes to), a proposal waiting for yes / no, and the one-line reason."""
        from robot.body.target import parse_spot

        def item(s: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
            out = {"hole": s["hole"], "bin": s["bin"], "color": s.get("color"), **extra}
            sp = parse_spot(str(s["hole"]))
            if sp is not None:
                out["xy"] = [int(sp[0]), int(sp[1])]
            return out
        snap = self.hands.snapshot()
        queue = ([snap["active"]] if snap["active"] else []) + list(snap["pending"])
        steps = [item(s, n=k + 1, active=bool(snap["active"]) and k == 0) for k, s in enumerate(queue)]
        why = ""
        if queue:
            why = (self.hands.tasks.get(queue[0].get("task"), {}) or {}).get("why", "")
        proposal: List[Dict[str, Any]] = []
        pend = self.pending
        if pend and pend.get("kind") in ("confirm", "go") and pend.get("steps"):
            proposal = [item(s) for s in pend["steps"]]
            why = pend.get("why") or why
        return {"steps": steps, "proposal": proposal, "why": why,
                "question": self.question if proposal else "", "held": bool(
                    getattr(getattr(self, "hand_guard", None), "holding", False))}

    def _reason(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Understanding v2: world model -> the LLM thinks and decides -> checks -> act."""
        state["next"] = "end"
        text = state["text"]
        view = self._view(text)
        state["view"] = view
        reading = self._reading(fresh=False)
        world = self._world(view, reading, state.get("proposal", ""))
        world.pointing = self._pointed(state.get("t_heard"), world)
        if world.pointing:
            state["trace"]["pointing"] = world.pointing
        # 8 Dec: a move takes ~2-3.5 s of thinking; silence that long feels like "it did not hear me".
        # If no reply has started after think_filler_s, a short "Let me think." (never for quick replies)
        replied = threading.Event()
        filler_s = float(self.opts.get("think_filler_s", 1.8) or 0)
        timer = None
        if filler_s > 0 and isinstance(self.voice, Mouth):
            def filler() -> None:
                if not replied.is_set():
                    self.voice.say(next(self._fillers))
                    state["trace"]["filler"] = True
            timer = threading.Timer(filler_s, filler)
            timer.daemon = True
            timer.start()

        def on_sentence(s: str) -> None:
            replied.set()
            self._say(state, s)
        try:
            d = self.reasoner.decide(text, world, on_sentence if self.stream else None)
        finally:
            replied.set()
            if timer is not None:
                timer.cancel()
        if d.action == "look":
            # the tool: a fresh, careful look (OpenCV + the VLM while the arm rests), then decide again
            state["trace"]["looked"] = True
            reading = self._reading(fresh=True)
            world = self._world(view, reading, state.get("proposal", ""))
            world.looked = True
            world.pointing = self._pointed(state.get("t_heard"), world)
            d = self.reasoner.decide(text, world, on_sentence if self.stream else None)
            if d.action == "look":
                from robot.senses.scene_vlm import describe
                d = Decision(action="answer", say="I looked again. " + (describe(reading) if reading else ""),
                             trace=d.trace)
        state["trace"]["reasoner"] = d.brief()
        state["trace"]["reasoner_trace"] = d.trace
        state["trace"]["llm_s"] = d.trace.get("total_s")                 # the latency report reads these
        if d.trace.get("first_token_s") is not None:
            state["trace"]["llm_first_token_s"] = d.trace["first_token_s"]
        state["trace"]["world"] = [o.label() + (f" [{o.status}]" if o.status else "") for o in world.objs]
        self._carry_out(state, d)
        return state

    def _carry_out(self, state: Dict[str, Any], d: Decision) -> None:
        a, text = d.action, state["text"]
        state["intent"] = a
        if a not in ("answer", "ask", "look", "ignore"):
            self.pending = None                  # an open offer is replaced by what happens now
        if a in ("move", "propose") and (d.moves or d.mode == "replace"):
            steps = d.steps()
            if a == "propose" and not steps:
                self.pending = {"kind": "confirm", "llm": True, "steps": [], "mode": "replace", "text": text,
                                "reason": d.think}
                self._ask(state, "Shall I drop all the waiting pills?")
                return
            if a == "propose":
                self.pending = {"kind": "confirm", "llm": True, "steps": steps, "mode": d.mode, "text": text,
                                "reason": d.think, "why": d.why}
                state["trace"]["asked"] = "propose"
                # the LLM's own question only if it names every colour and bin of the moves (a "yes"
                # must run exactly what was asked); otherwise the sentence is built from the moves
                said = (d.say or "").lower()
                fits = said.rstrip().endswith("?") and all(
                    f"bin {s['bin']}" in said and (s.get("color") or "") in said for s in steps)
                q = d.say if fits else ((d.why.rstrip(".") + ". ") if d.why else "") + \
                    "Shall I put " + self._proposal(steps) + "?"
                self._ask(state, q)
                return
            self.question, self.dialog = "", []
            if self.hands.stop_epoch != state["epoch"]:
                self._say(state, "I stopped, so I will not start that. Tell me again if you still want it.")
                return
            unsure = [o for o, _ in d.moves if o.unsure]
            if unsure:
                o = unsure[0]
                self.pending = {"kind": "confirm", "llm": True, "steps": steps, "mode": d.mode, "text": text,
                                "reason": d.think}
                state["trace"]["asked"] = "confirm colour"
                self._say(state, f"I think the pill {o.where} is {o.color}, but I am not fully sure. Should I move it?")
                return
            if self.opts.get("confirm_before_moving") and steps:
                self.pending = {"kind": "go", "llm": True, "steps": steps, "mode": d.mode, "text": text,
                                "reason": d.think}
                self._say(state, self._announce(steps) + " Shall I?")
                return
            self._queue(state, steps, d.mode, text, reason=d.think, why=d.why)
            return
        if a in ("move", "propose"):
            a = "ask"                                     # nothing to move: ask what they want
        if a == "ask":
            if d.spoken:
                self.question = d.spoken
                self.dialog.insert(0, text)
                del self.dialog[3:]
            else:
                self._ask(state, d.say or "Sorry, could you say that again?")
            return
        self.question, self.dialog = "", []
        if a == "answer":
            if not d.spoken:
                self._say(state, d.say or "Sorry, I am not sure. Could you ask me again?")
            if _SEE.search(normalise_text(text)):
                self.tell_scene(d.say or d.spoken)
        elif a == "goodbye":
            self._say(state, d.say or "Goodbye. It was nice working with you.")
            state["go_on"] = False
        elif a == "ignore":
            state["trace"]["ignored"] = True
        elif a == "cancel" and not self.hands.busy() and d.say:
            # nothing waits: "cancel" was the LLM's way of saying "I won't" - say its answer instead
            # of "There is nothing to cancel." (eval 8 Dec: "Don't put the top left pill in bin 1.")
            self._say(state, d.say)
        else:
            self._control(state, a)

    # ============================================================ LLM path ===
    def _view(self, text: str = "") -> View:
        snap = self.hands.snapshot()
        table: Dict[str, Dict[str, Any]] = {}
        outside: List[Dict[str, str]] = []
        try:
            scene = self.eyes.look(use_vlm=True)
            gone = set(self.hands.recent_done())
            for h in scene.holes:
                table[h.name] = {"occupied": h.occupied and h.name not in gone,
                                 "color": h.color if h.occupied else None, "uncertain": h.uncertain}
            outside = [{"color": s.color, "place": s.place()} for s in getattr(scene, "spots", [])]
            reading = getattr(self.scene_reader, "latest", None)
            if reading is not None and time.time() - reading.t < 120:
                # the VLM-checked reading knows more: lying on the holder, on a bin's edge, on the floor
                outside = [{"color": t.color, "place": ("lying " if t.pose == "lying" and t.on in
                                                        ("table", "holder top", "floor", "bin edge") else "")
                            + t.where} for t in reading.elsewhere()]
        except Exception as exc:  # noqa: BLE001
            log.warning("Looking failed: %s", exc)
        active = snap["active"]
        problem = None
        try:
            problem = self.arm.ready()
        except Exception:  # noqa: BLE001
            pass
        if snap["stopped"] or (problem and not active):
            arm = "stopped by the emergency stop; it must go home before it can move again"
        elif active:
            phase = (snap.get("arm") or {}).get("phase") or ""
            arm = (f"moving the {active.get('color') or ''} pill from the {active['hole']} hole to bin "
                   f"{active['bin']}" + (f" (phase {phase})" if phase else ""))
        elif snap["paused"]:
            arm = "paused, waiting for the person to say continue"
        else:
            arm = "idle at its rest pose"
        bins: Dict[int, List[str]] = {}
        for r in list(self.hands.history):
            if r.get("outcome") in ("done", "dropped?"):
                bins.setdefault(r["bin"], []).append(r.get("color") or "pill")
        history = list(self.history)
        for i in range(len(history) - 1, -1, -1):       # leave out the sentence being answered now
            if history[i] == ("person", text):
                del history[i]
                break
        return View(holes=self.holes, n_bins=self.n_bins, table=table,
                    active={"hole": active["hole"], "bin": active["bin"], "color": active.get("color")}
                    if active else None,
                    waiting=[{"hole": s["hole"], "bin": s["bin"], "color": s.get("color")} for s in snap["pending"]],
                    arm=arm, bins=bins, outside=outside, last_done=self.last_move, last_bin=self.last_bin,
                    last_why=self.last_why, question=self.question, history=history,
                    session=self._session_notes(), told=self._told_note(table, outside))

    def _reading(self, fresh: bool = False) -> Any:
        """What the robot sees now (holes + everything else). fresh: look again, with the VLM if allowed."""
        r = self.scene_reader
        if r is not None:
            try:
                # always a fresh OpenCV look (~10 ms; the VLM's earlier verdicts still apply);
                # fresh=True also asks the VLM about new finds while the arm rests
                return r.read(use_vlm=fresh and not self.hands.busy())
            except Exception:  # noqa: BLE001
                log.exception("scene reading failed")
        try:
            from robot.senses.scene_vlm import reading_from_scene
            return reading_from_scene(self.eyes.look(use_vlm=False))
        except Exception:  # noqa: BLE001
            return None

    def _placed_pill(self, view: View, text: str) -> Optional[tuple]:
        """The sentence says WHERE the pill is ("the blue pill near bin 1", "the red one on the table",
        "the one on top of the holder"). Returns None (no such place said / it is in the holder) or
        (place, steps, words): steps to do, or words to say. 7 Dec: "Put the blue pill near the bin 1
        to bin 1" moved the blue pill from a HOLE - a pill the person did not mean."""
        p = parse(text)
        if not p.items:
            return None
        place = place_said(text)
        if place is None or place == "holder":
            return None
        reading = self._reading()
        if reading is None:
            return None
        cs = colours_said(text)
        hits = [t for t in reading.things if (not cs or t.color in cs) and matches_place(t, place)]
        what = (f"{cs[0]} " if len(cs) == 1 else "")
        if not hits:
            others = [t for t in reading.things if (not cs or t.color in cs)]
            from robot.brain.scene_talk import _where_list
            return (place, [], f"I don't see a {what}pill{place_words(place)}."
                    + (f" The {what}pill{'s are' if len(others) > 1 else ' is'} {_where_list(others)}." if others else ""))
        if place.startswith("bin"):
            return (place, [], f"That {what}pill is already in {place}. I don't take pills out of the bins.")
        if place == "floor":
            return (place, [], f"The {what}pill on the floor is out of my reach. Could you pick it up?")
        if getattr(self.arm, "picks_anywhere", False):
            steps, question = self._outside_steps(view, text)
            if steps and not question:
                return (place, steps, "")
        t = hits[0]
        lying = "lying " if getattr(t, "pose", "") == "lying" and t.on in ("table", "holder top", "floor", "bin edge") else ""
        return (place, [], f"The {t.color} one is {lying}{t.where}. I can't pick it up there yet, I only learned "
                           "to pick from the holder. If you put it into a free hole, I'll take it.")

    def _outside_steps(self, view: View, text: str) -> tuple:
        """Pick-from-anywhere steps for the pills of the colours said that lie OUTSIDE the holder
        (on the table, on top of the holder). Never from a bin (that is the finished place) and
        never from the floor (out of reach). Returns (steps, question): question = "" -> do it."""
        from robot.body.target import spot_label
        from robot.brain.planner import said_colors
        want, _ = said_colors(text)
        reading = getattr(self.scene_reader, "latest", None)
        if reading is None or not want:
            return [], ""
        area = None
        try:
            area = self.eyes._spot_masks((480, 640))["area"]
        except Exception:  # noqa: BLE001
            pass
        cands = [t for t in reading.things if t.color in want and t.on in ("table", "holder top")
                 and t.x >= 0 and (area is None or bool(area[min(479, t.y), min(639, t.x)]))]
        if not cands:
            return [], ""
        counts = said_counts(text)
        steps = []
        for c in want:
            mine = [t for t in cands if t.color == c]
            n = len(mine) if re.search(r"\b(?:all|both|every)\b", normalise_text(text)) else counts.get(c, 1)
            steps += [{"hole": spot_label(t.x, t.y, getattr(t, "angle", None) if t.pose == "lying" else None),
                       "where": t.where, "color": t.color} for t in mine[:n]]
        bins = {int(b) for b in re.findall(r"\bbin\s*(\d)\b", normalise_text(text))}
        bins = {b for b in bins if 1 <= b <= self.n_bins}
        if len(bins) == 1:
            b = next(iter(bins))
            return [{**s, "bin": b} for s in steps], ""
        steps = [{**s, "bin": 1} for s in steps]
        what = f"the {steps[0]['color']} one {steps[0]['where']}" if len(steps) == 1 else "them"
        return steps, f"Shall I put {what} in bin 1?"

    def _session_notes(self) -> List[str]:
        """The person's earlier requests in this session and how they went (newest last)."""
        notes = []
        for tid in sorted(self.hands.tasks)[-6:]:
            task = self.hands.tasks[tid]
            last: Dict[Any, Dict[str, Any]] = {}
            for r in task.get("results", []):
                last[r.get("id")] = r
            done = [f"{r.get('color') or 'pill'} {r['hole']} -> bin {r['bin']}: {r.get('outcome')}" for r in last.values()]
            waiting = len(task.get("steps", [])) - len(last)
            why = (task.get("reason") or "").strip()
            notes.append(f'asked "{task.get("text") or "?"}" -> ' + ("; ".join(done) or "not started")
                         + (f" ({waiting} still to do)" if waiting > 0 and done else "")
                         + (f" | why: {why[:200]}" if why else ""))
        return notes

    def _told_note(self, table: Dict[str, Dict[str, Any]], outside: List[Dict[str, str]]) -> str:
        if self.told_scene is None:
            return ""
        now = (tuple(sorted((h, v.get("color") or "") for h, v in table.items() if v.get("occupied"))),
               tuple(sorted((o["color"], o["place"]) for o in outside)))
        mins = int((time.time() - self.told_at) / 60)
        when = "just now" if mins < 1 else f"{mins} min ago"
        same = "nothing changed since" if now == self.told_scene else "some things changed since"
        return f"what is on the table ({when}; {same})."

    def tell_scene(self, text: str, table_key: Optional[tuple] = None) -> None:
        """The robot described the table: remember that the person knows it now."""
        self.told_scene = table_key if table_key is not None else self._table_key()
        self.told_at = time.time()

    def _table_key(self) -> Optional[tuple]:
        try:
            v = self._view()
            return (tuple(sorted((h, x.get("color") or "") for h, x in v.table.items() if x.get("occupied"))),
                    tuple(sorted((o["color"], o["place"]) for o in v.outside)))
        except Exception:  # noqa: BLE001
            return None

    def _plan(self, state: Dict[str, Any]) -> Dict[str, Any]:
        state["next"] = "end"
        view = self._view(state["text"])
        state["view"] = view
        pend, self.which_pending = self.which_pending, None
        if pend is not None and self.question:
            steps = self._answer_which(pend, view, state["text"])
            if steps is not None:
                state["trace"]["answer"] = "which answered: " + ", ".join(f"{s['hole']}->{s['bin']}" for s in steps)
                self.question, self.dialog = "", []
                self._queue(state, steps, pend["mode"], pend["text"])
                return state
        placed = self._placed_pill(view, state["text"])
        if placed is not None:
            state["trace"]["answer"] = "place said: " + placed[0]
            if placed[1]:
                self.question, self.dialog = "", []
                self._queue(state, placed[1], "add", state["text"])
            else:
                self._say(state, placed[2])
            return state
        out = outside_problem(view, state["text"]) if parse(state["text"]).items else None
        if out is not None and getattr(self.arm, "picks_anywhere", False):
            # 7 Dec: a model trained with point targets picks the pill where it lies
            steps, question = self._outside_steps(view, state["text"])
            if steps and question:
                self.pending = {"kind": "confirm", "llm": True, "steps": steps, "mode": "add", "text": state["text"]}
                state["trace"]["asked"] = "propose bin (pick anywhere)"
                self._ask(state, question)
                return state
            if steps:
                state["trace"]["answer"] = "pick anywhere: " + ", ".join(f"{s['where']}->{s['bin']}" for s in steps)
                self.question, self.dialog = "", []
                self._queue(state, steps, "add", state["text"])
                return state
        if out is not None:
            # a pill that lies in a bin or on the table: fixed answer, no LLM (2 Dec: the LLM
            # copied its "I do not see a yellow pill" example although it saw it on the table)
            state["trace"]["answer"] = "outside"
            self.question, self.dialog = "", []
            self._say(state, out.say)
            return state
        user = user_message(view, state["text"])
        state["user_msg"] = user
        t0 = time.monotonic()
        on_sentence = (lambda s: self._say(state, s)) if self.stream else None
        data, spoken = ask_llm(self.llm, self.system, user, on_sentence)
        state["trace"]["llm_s"] = round(time.monotonic() - t0, 2)
        timing = getattr(self.llm, "last_timing", None) or {}
        if timing.get("first_token_s") is not None:
            state["trace"]["llm_first_token_s"] = timing["first_token_s"]
        plan = normalise_plan(data, self.holes)
        state["trace"]["llm"] = plan.brief() if plan else None
        if plan is None:
            state["trace"]["llm_failed"] = True
            log.warning("The LLM gave no usable answer - using the rule reader for this sentence.")
            state["next"] = "rules"
            return state
        state["plan"], state["spoken"] = plan, spoken
        state["next"] = "check"
        return state

    def _check(self, state: Dict[str, Any]) -> Dict[str, Any]:
        plan: Plan = state["plan"]
        problems = (check_action(plan, state["text"]) + check_promise(plan, state["view"])
                    + check_denial(plan, state["view"])
                    + check_plan(plan, state["view"], state["text"], self.dialog if self.question else []))
        if problems:
            state["trace"].setdefault("problems", []).append([str(p) for p in problems])
        if not problems:
            state["next"] = "apply"
            return state
        state["next"] = "end"
        kinds = {getattr(p, "kind", "other") for p in problems}
        if kinds - {"which", "which_bin"} == {"need_bin"} and plan.steps and all(s.get("hole") for s in plan.steps):
            # INTUITIVE (3 Dec): the person did not say a bin ("sort them by colour", "clean up the
            # holder") and the LLM chose bins. Instead of a bare "which bin?", the robot proposes
            # its plan in one sentence; a plain "yes" runs it, "no" or another bin changes it.
            view: View = state["view"]
            steps = [{"hole": s["hole"], "bin": s["bin"], "color": view.color(s["hole"])} for s in plan.steps]
            mine = self._propose(view, state["text"], "bin")
            if mine and {s["hole"] for s in mine} != {s["hole"] for s in steps}:
                steps = mine                  # the LLM left pills out ("tidy up the holder": only the red ones)
            self.pending = {"kind": "confirm", "llm": True, "steps": steps, "mode": plan.mode, "text": state["text"]}
            state["trace"]["asked"] = "propose bins"
            self._ask(state, "Shall I put " + self._proposal(steps) + "?")
            return state
        if not kinds & {"negated", "outside", "empty_holder", "color", "need_bin", "action"} \
                and self.opts.get("choose_for_me", True):
            # the sentence itself says how many of which colour go to which bin: solve it in fixed
            # code ("one red and one blue in bin 2 and the other two in bin 1"; "pick that red one and
            # put it in bin 1" with one red pill - 7 Dec: the LLM named an empty hole, then asked)
            steps = self._choose_steps(state["view"], state["text"])
            if steps:
                state["trace"]["answer"] = "solved: " + ", ".join(f"{s['hole']}->{s['bin']}" for s in steps)
                state["chose"] = len(steps) == 1
                self.question, self.dialog = "", []
                self._queue(state, steps, "add", state["text"])
                return state
        if kinds <= {"which", "which_bin", "count"} and kinds & {"which", "which_bin"} \
                and self.opts.get("choose_for_me", True) and self._equal_choice(state["view"], state["text"]):
            # INTUITIVE (7 Dec): "put one red pill in bin 2" with three red pills. The pills are the
            # same to the person - a helper just takes one and says which. Only asked when the
            # candidates differ (no colour said and different colours: see _which_problems).
            view = state["view"]
            pend = {"plan_ok": True, "mode": plan.mode, "text": state["text"], "kind": "which", "bin": None,
                    "steps": [{"hole": s["hole"], "bin": s["bin"], "color": view.color(s["hole"])} for s in plan.steps]}
            p = next(x for x in problems if getattr(x, "kind", "") in ("which", "which_bin"))
            m = re.search(r"bin (\d+)", p.say)
            if p.kind == "which_bin" and m:
                pend["bin"] = int(m.group(1))
            steps = self._answer_which(pend, view, "you choose")
            if steps:
                state["trace"]["answer"] = "chose myself: " + ", ".join(f"{s['hole']}->{s['bin']}" for s in steps)
                state["chose"] = True
                self.question, self.dialog = "", []
                self._queue(state, steps, plan.mode, state["text"])
                return state
        # Answered at once, without a second LLM round (the fixed answer is better and faster):
        for kind in ("outside", "empty_holder", "negated", "which", "which_bin"):
            if kind in kinds:
                p = next(x for x in problems if getattr(x, "kind", "") == kind)
                state["trace"]["answer"] = kind
                if kind in ("which", "which_bin"):
                    self._ask(state, p.say)
                    others = [x for x in problems if getattr(x, "kind", "") not in ("which", "which_bin")]
                    if True:                  # kept; the answer is built from the counts said
                        view: View = state["view"]
                        m = re.search(r"bin (\d+)", p.say)
                        self.which_pending = {
                            "plan_ok": not others,
                            "steps": [{"hole": s["hole"], "bin": s["bin"], "color": view.color(s["hole"])}
                                      for s in plan.steps],
                            "mode": plan.mode, "text": state["text"], "kind": kind,
                            "bin": int(m.group(1)) if kind == "which_bin" and m else None}
                else:
                    self.question, self.dialog = "", []
                    self._say(state, p.say)
                return state
        if kinds == {"color"}:
            # the only problem: the hole holds another colour than the person said. Propose the
            # move and let a plain yes / no decide (E5, 2 Dec: it asked the same thing twice).
            p = problems[0]
            view: View = state["view"]
            steps = [{"hole": s["hole"], "bin": s["bin"], "color": view.color(s["hole"])} for s in plan.steps]
            self.pending = {"kind": "confirm", "llm": True, "steps": steps, "mode": plan.mode, "text": state["text"]}
            state["trace"]["asked"] = "confirm colour"
            self._ask(state, p.say)
            return state
        if not state.get("repaired"):
            state["repaired"] = True
            history = [{"role": "user", "content": state["user_msg"]},
                       {"role": "assistant", "content": json_dump(plan)}]
            data, _ = ask_llm(self.llm, self.system, repair_message(problems), None, history=history)
            fixed = normalise_plan(data, self.holes)
            state["trace"]["repair"] = fixed.brief() if fixed else None
            if fixed is not None:
                state["plan"] = fixed
                state["next"] = "check"
                return state
        # still not safe: ask instead of moving, with the most useful fixed answer
        state["next"] = "end"
        order = ("need_bin", "empty", "bin", "count", "color", "action", "other")
        best = sorted((p for p in problems if getattr(p, "say", "")),
                      key=lambda p: order.index(p.kind) if p.kind in order else len(order))
        self._ask(state, best[0].say if best else
                  "I am not sure what you want me to do. Please tell me the colour and the bin again.")
        return state

    def _choose_steps(self, view: Optional[View], text: str) -> List[Dict[str, Any]]:
        """Steps for a request whose colours, counts and bins were said, with the pills chosen by the
        robot ("put one red pill in bin 2" with three red pills). [] = it cannot be decided safely."""
        if view is None:
            return []
        need = said_counts_by_bin(text)
        wild = any("*" in cs for cs in need.values())       # "the other ones", "the rest": any colour
        if not wild and not self._equal_choice(view, text):
            return []
        if not need:
            counts = said_counts(text)
            bins = {int(b) for b in re.findall(r"\bbin\s*(\d)\b", normalise_text(text))}
            if not counts or len(bins) != 1:
                return []
            need = {next(iter(bins)): counts}
        if any(not 1 <= b <= self.n_bins for b in need):
            return []
        pend = {"steps": [], "text": text, "bin": None, "mode": "add", "kind": "which", "plan_ok": False}
        return self._answer_which(pend, view, "you choose") or []

    def _equal_choice(self, view: View, text: str) -> bool:
        """The pills to choose from look the same to the person: a colour was said (or every free
        pill has one colour). "Put a pill in bin 2" with a red and a blue pill: that is asked."""
        from robot.brain.planner import said_colors
        want, _ = said_colors(" ".join([text, *self.dialog[:1]]))
        if want:
            return True
        busy = {s["hole"] for s in view.waiting} | ({view.active["hole"]} if view.active else set())
        return len({view.color(h) for h in view.holes if view.has_pill(h) and h not in busy}) <= 1

    def _propose(self, view: Optional[View], text: str, question: str) -> List[Dict[str, Any]]:
        """INTUITIVE (3 Dec): the LLM wants to ask "which bin?" for a request without any bin
        ("sort the pills by colour", "clean up the holder", "put the red ones away"). The robot
        thinks of a sensible plan and proposes it (a plain yes runs it):
          * sort / separate / group by colour -> each colour its own bin (if there are enough bins)
          * everything / clean up / empty / them -> all pills into bin 1
          * a colour that was said -> those pills into bin 1"""
        if view is None or "bin" not in question.lower() or re.search(r"\b(?:bin|box|bowl)s?\b", text.lower()):
            return []
        t = normalise_text(text)
        busy = {s["hole"] for s in view.waiting} | ({view.active["hole"]} if view.active else set())
        free = [h for h in view.holes if view.has_pill(h) and h not in busy]
        if not free:
            return []
        colors: List[str] = []
        for h in free:
            c = view.color(h) or "?"
            if c not in colors:
                colors.append(c)
        if re.search(r"\b(?:sort|separate|group|organi[sz]e|split|by colou?r|each colou?r|same colou?r|"
                     r"own bin|together)\b", t):
            if "?" in colors or len(colors) > view.n_bins:
                return []
            return [{"hole": h, "bin": colors.index(view.color(h)) + 1, "color": view.color(h)} for h in free]
        from robot.brain.planner import said_colors
        want, excl = said_colors(text)
        if want:
            holes = [h for h in free if view.color(h) in want]
        elif re.search(r"\b(?:all|every|everything|them|clean|clear|empty|tidy|rest|remaining|pills)\b", t):
            holes = [h for h in free if view.color(h) not in (excl or [])]
        else:
            return []
        return [{"hole": h, "bin": 1, "color": view.color(h)} for h in holes]

    @staticmethod
    def _proposal(steps: List[Dict[str, Any]]) -> str:
        """'the two red pills in bin 1 and the blue pill in bin 2'"""
        groups: Dict[Any, int] = {}
        for s in steps:
            k = (s.get("color") or "", s["bin"])
            groups[k] = groups.get(k, 0) + 1
        words = {1: "the", 2: "the two", 3: "the three", 4: "the four"}
        parts = [f"{words.get(n, str(n))} {c + ' ' if c else ''}pill{'s' if n > 1 else ''} in bin {b}"
                 for (c, b), n in groups.items()]
        return _join(parts)

    def _offer_retry(self, steps: List[Dict[str, Any]]) -> None:
        """The hands gave up on some pills and asked "Shall I try again?": a yes / "try again" queues them."""
        self.pending = {"kind": "retry", "llm": True, "steps": steps, "mode": "add", "text": "try again"}
        self.question = "Shall I try again?"

    def _answer_which(self, pend: Dict[str, Any], view: View, text: str) -> Optional[List[Dict[str, Any]]]:
        """The answer to "which one?" -> the complete list of steps, or None (then the LLM decides).
        'your choice' -> the kept plan as it is; 'the bottom left one' -> the kept plan with that hole
        put in for a pill of the same colour (for "which goes to bin 2?": into bin 2)."""
        steps = [dict(s) for s in pend["steps"]]
        named = [h for h in holes_named(text, view.holes) if view.has_pill(h)]
        if parse(text).items and not named and not delegates(text):
            return None                                   # a new request, not an answer
        if not named and not delegates(text):
            return None
        # Build the answer from what was SAID, per bin ("one red and one blue in bin 1 and the other
        # red and blue in bin 2"), not from the LLM's plan (3 Dec: its plan held only the red pills,
        # or two red pills for "one red and one blue").
        need = said_counts_by_bin(pend["text"])
        if not need:
            counts = said_counts(pend["text"])
            bins = {s["bin"] for s in steps}
            if counts and len(bins) == 1:
                need = {next(iter(bins)): counts}
        if need:
            busy = {s["hole"] for s in self.hands.snapshot()["pending"]}
            wild = any("*" in cs for cs in need.values())
            if not wild and any(view.color(h) not in {c for cs in need.values() for c in cs} for h in named):
                return None                               # a hole of a colour that was not asked for
            out: List[Dict[str, Any]] = []
            used: set = set()

            def take(h: str, b: int, c: str) -> None:
                out.append({"hole": h, "bin": b, "color": c})
                used.add(h)
                need[b][c] -= 1
            # 1. the holes the person named: into the bin the question was about, else where they fit
            for h in named:
                c = view.color(h)
                order = ([pend["bin"]] if pend.get("bin") in need else []) + sorted(need)
                b = next((b for b in order if need[b].get(c, 0) > 0), None)
                if b is None or h in busy:
                    return None
                take(h, b, c)
            # 2. the rest: the LLM's choice first (same colour and bin), then any free pill of that colour
            for b in sorted(need):
                for c in [c for c in need[b] if c != "*"]:
                    prefer = [s["hole"] for s in steps if s.get("color") == c and s["bin"] == b]
                    for h in prefer + [h for h in view.holes if view.has_pill(h) and view.color(h) == c]:
                        if need[b][c] <= 0:
                            break
                        if h not in used and h not in busy and view.has_pill(h) and view.color(h) == c:
                            take(h, b, c)
                    if need[b][c] > 0:
                        return None
            # 3. "the other two" / "the rest": any free pills that are left (-1 = all of them)
            for b in sorted(need):
                if "*" in need[b]:
                    left = [h for h in view.holes if view.has_pill(h) and h not in used and h not in busy]
                    want = len(left) if need[b]["*"] < 0 else need[b]["*"]
                    if want > len(left) or not left:
                        return None
                    for h in left[:want]:
                        out.append({"hole": h, "bin": b, "color": view.color(h)})
                        used.add(h)
            return out
        if not pend.get("plan_ok"):
            return None                                   # nothing reliable to complete: the LLM decides
        if named:
            for h in named:
                c = view.color(h)
                if any(s["hole"] == h for s in steps) and pend["kind"] != "which_bin":
                    continue
                same = [s for s in steps if s.get("color") == c]
                if not same:
                    return None                           # that colour was not asked for
                want_bin = pend.get("bin")
                target = next((s for s in same if want_bin is not None and s["bin"] == want_bin), None) \
                    or next((s for s in same if s["hole"] not in named), None)
                if target is None:
                    return None
                other = next((s for s in steps if s["hole"] == h), None)
                if other is not None and other is not target:
                    other["hole"] = target["hole"]          # swap (split over two bins)
                target["hole"] = h
        holes = [s["hole"] for s in steps]
        if len(set(holes)) != len(holes) or not all(view.has_pill(h) for h in holes):
            return None
        for s in steps:
            s["color"] = view.color(s["hole"])
        return steps

    def _queued(self, kind: str, value: str) -> bool:
        """Is a pill of this hole / colour moving now or waiting? ("all": anything at all)"""
        snap = self.hands.snapshot()
        steps = ([snap["active"]] if snap["active"] else []) + list(snap["pending"])
        if kind == "hole":
            return any(s["hole"] == value for s in steps)
        if kind == "color":
            return any(s.get("color") == value for s in steps)
        return bool(steps)

    def _ask(self, state: Dict[str, Any], question: str) -> None:
        if question and question == self.question and self.dialog:
            # 7 Dec: "Into which bin ...?" -> "Your choice." -> the same question again. Never loop.
            state["trace"]["loop"] = question
            question = ("Sorry, I'm not sure what you mean. Tell me the colour and the bin in one "
                        "sentence, like: the red one into bin 1.")
        self.question = question
        self.dialog.insert(0, state["text"])
        del self.dialog[3:]
        self._say(state, question)

    def _apply(self, state: Dict[str, Any]) -> Dict[str, Any]:
        state["next"] = "end"
        plan: Plan = state["plan"]
        a = plan.action
        spoken = state.get("spoken") or ""
        state["intent"] = a

        def say_llm(default: str = "") -> None:
            if spoken:
                return                                    # already spoken while it was written
            self._say(state, plan.say or default)

        if a == "ask" and self.opts.get("choose_for_me", True) and re.search(r"\bwhich\b", (plan.say or "").lower()):
            # the LLM asks "which one?" about pills that are the same to the person: choose (fixed code)
            steps = self._choose_steps(state.get("view"), state["text"])
            if steps:
                state["trace"]["answer"] = "chose myself: " + ", ".join(f"{s['hole']}->{s['bin']}" for s in steps)
                state["chose"] = True
                self.question, self.dialog = "", []
                self._queue(state, steps, "add", state["text"])
                return state
        if a == "ask":
            prop = self._propose(state.get("view"), state["text"], plan.say or spoken or "")
            if prop:
                self.pending = {"kind": "confirm", "llm": True, "steps": prop, "mode": "add", "text": state["text"]}
                state["trace"]["asked"] = "propose plan"
                # the LLM's "which bin?" may already be spoken (streamed): then "Or shall I ...?"
                self._ask(state, ("Or shall I put " if spoken else "Shall I put ") + self._proposal(prop) + "?")
                return state
        if a == "ask":
            if spoken:
                self.question = spoken
                self.dialog.insert(0, state["text"])
                del self.dialog[3:]
            else:
                self._ask(state, plan.say or "Can you say that again, please?")
            return state
        self.question, self.dialog = "", []
        if a == "plan":
            self._plan_steps(state, plan)
        elif a == "chat":
            say_llm("I can move pills for you. For example, say: put the red pill in bin 2.")
            if _SEE.search(normalise_text(state["text"])):
                self.tell_scene(plan.say or spoken)
        elif a == "goodbye":
            say_llm("Goodbye. It was nice working with you.")
            state["go_on"] = False
        elif a == "ignore":
            state["trace"]["ignored"] = True
        else:
            self._control(state, a)
        return state

    def _plan_steps(self, state: Dict[str, Any], plan: Plan) -> None:
        view: View = state["view"]
        steps = [{"hole": s["hole"], "bin": s["bin"], "color": view.color(s["hole"])} for s in plan.steps]
        if plan.mode == "add" and not steps:
            # a "plan" without a single step ("Restart." -> "Okay." and nothing happened, 2 Dec)
            useful = plan.say and plan.say.strip().rstrip(".!").lower() not in ("okay", "ok", "sure", "alright",
                                                                               "all right", "yes")
            pills = scene_words(view)
            self._say(state, plan.say if useful else
                      ("Which pill should I move, and into which bin?" if pills
                       else "The pill holder is empty. Put pills into the holes, then tell me what to move."))
            return
        if self.hands.stop_epoch != state["epoch"]:
            self._say(state, "I stopped, so I will not start that. Tell me again if you still want it.")
            return
        problem = None
        try:
            problem = self.arm.ready()
        except Exception:  # noqa: BLE001
            pass
        if (problem or self.hands.stopped) and steps:
            # remember it: after "go home" the robot offers to do it (7 Dec: the request was forgotten)
            self.after_home = {"steps": steps, "mode": plan.mode, "text": state["text"]}
            self._say(state, "My arm is stopped. Say go home first, then I'll do that.")
            return
        waiting = {s["hole"] for s in view.waiting}
        new = [s for s in steps if plan.mode == "add" or s["hole"] not in waiting]
        unsure = [s for s in new if view.table.get(s["hole"], {}).get("uncertain")]
        if unsure:
            s = unsure[0]
            self.pending = {"kind": "confirm", "llm": True, "steps": steps, "mode": plan.mode,
                            "text": state["text"]}
            state["trace"]["asked"] = "confirm"
            self._say(state, f"I think the pill in the {s['hole']} hole is {s['color'] or 'there'}, "
                             "but I am not fully sure. Should I move it?")
            return
        if self.opts.get("confirm_before_moving") and steps:
            self.pending = {"kind": "go", "llm": True, "steps": steps, "mode": plan.mode,
                            "text": state["text"]}
            state["trace"]["asked"] = "go"
            self._say(state, self._announce(steps) + " Shall I?")
            return
        self._queue(state, steps, plan.mode, state["text"])

    def _queue(self, state: Dict[str, Any], steps: List[Dict[str, Any]], mode: str, text: str,
               reason: str = "", why: str = "") -> None:
        """Say the plan in one short sentence, then give it to the hands."""
        if steps and text != "continue":
            problem = None
            try:
                problem = self.arm.ready()
            except Exception:  # noqa: BLE001
                pass
            if problem or self.hands.stopped:
                # remember it: after "go home" the robot offers to do it (7 Dec: the request was forgotten)
                self.after_home = {"steps": steps, "mode": mode, "text": text}
                self._say(state, "My arm is stopped. Say go home first, then I'll do that.")
                return
        if steps and self.hands.paused:
            # 8 Dec: after "Wait." every new "yes" / "pick that" only queued behind the pause and the
            # arm never moved. A new request or a yes means: go on.
            self.hands.resume()
            state["trace"]["resumed_pause"] = True
        later = self.hands.busy()
        if mode == "replace":
            active = self.hands.snapshot()["active"]
            if not steps:
                self._say(state, "Okay. Nothing else is waiting now."
                          + (" I finish the pill I am moving." if active else ""))
            else:
                self._say(state, "Okay. Next I will move " + _join(
                    [f"the {s['color'] or 'pill'} pill to bin {s['bin']}" for s in steps]) + ".")
        elif later:
            self._say(state, "Okay. After this, I'll " + self._announce_short(steps) + ".")
        else:
            # 8 Dec: when choosing the pills took reasoning, the robot says why ("Blue is the only
            # pill that isn't red.") - the app shows it next to the highlighted pills too
            lead = (why.rstrip(".!") + ". ") if why else ""
            self._say(state, "Okay. " + lead + self._announce(steps, chose=bool(state.get("chose"))))
        try:
            if state.get("scene") is not None:
                scene_text = state["scene"].describe()
            elif state.get("view") is not None:
                scene_text = Scene(holes=[Hole(name=h, occupied=bool(v.get("occupied")), color=v.get("color"))
                                          for h, v in state["view"].table.items()]).describe()
            else:
                scene_text = ""
        except Exception:  # noqa: BLE001
            scene_text = ""
        self.last_why = (f"You said: {text}. I saw: {scene_text} So I chose " +
                         _join([f"the {s['color'] or 'pill'} pill in the {s['hole']} hole for bin {s['bin']}"
                                for s in steps]) + ".") if steps else self.last_why
        state["trace"]["steps"] = [f"{s['hole']}->bin {s['bin']}" for s in steps]
        tid = self.hands.add(steps, text, replace=(mode == "replace"))
        if reason and tid in self.hands.tasks:
            self.hands.tasks[tid]["reason"] = reason       # memory: "why did you pick the blue one?"
        if why and tid in self.hands.tasks:
            self.hands.tasks[tid]["why"] = why
        state["tasks"].append(tid)
        state["trace"]["queued"] = {"task": tid, "mode": mode, "after_current": later}

    def _control(self, state: Dict[str, Any], action: str) -> None:
        h = self.hands
        if action == "stop":
            was = h.busy()
            h.stop_now("asked to stop")
            self._say_safety(state, "I stopped." if was else "I am not moving.")
        elif action == "cancel":
            r = h.cancel("asked to cancel")
            n = len(r["dropped"])
            if r["active"] is not None:
                self._say(state, (f"Okay. I cancelled {n} waiting step{'s' if n != 1 else ''}. " if n else "Okay. ")
                          + "If my arm has not started yet, it stops now; otherwise I finish this pill.")
            else:
                self._say(state, f"Okay. I cancelled {n} waiting step{'s' if n != 1 else ''}." if n
                          else "There is nothing to cancel.")
        elif action == "pause":
            r = h.pause()
            if r["active"] is not None:
                self._say(state, "Okay. I wait as soon as this pill is done. Say continue when you are ready.")
            elif r["waiting"]:
                self._say(state, "Okay, I am waiting. Say continue when you are ready.")
            else:
                self._say(state, "Okay. I am not moving anything right now.")
        elif action == "resume":
            guard = getattr(self, "hand_guard", None)
            if guard is not None and guard.holding and guard.override():
                self._say(state, "Okay, I go on.")
                return
            n = h.resume()
            if n:
                self._say(state, "Okay, I continue.")
                return
            back = h.take_interrupted()
            if back and h.stopped:
                h.interrupted = back                       # keep it for after "go home"
                self._say(state, "My arm stopped. Say go home first, then say continue.")
                return
            if back:
                try:
                    scene = self.eyes.look(use_vlm=False)
                    # only the pills that are really still there (an emptied hole with glare reads
                    # "white, unsure" - 8 Dec: "continue" sent the arm back into an empty hole)
                    back = [s for s in back if scene.hole(s["hole"]) is not None
                            and still_holds(scene.hole(s["hole"]), s.get("color"), None)]
                except Exception:  # noqa: BLE001
                    pass
            if back:
                state["trace"]["resumed"] = [f"{s['hole']}->{s['bin']}" for s in back]
                self._queue(state, back, "add", "continue")
            else:
                self._say(state, "There is nothing waiting to continue.")
        elif action == "home":
            if h.busy():
                # 7 Dec: "Go home." while it moved got "I am still moving. Say stop first ...". The person
                # wants it home: stop now (the rest is kept for "continue"), then the slow way home.
                h.stop_now("asked to go home")
                if not h.wait_idle(8):
                    self._say_safety(state, "I stopped. Say go home again when it is safe.")
                    return
                self._say(state, "Okay. I stop and go back to my rest pose, slowly. Say continue later "
                                 "and I finish the rest.")
            else:
                self._say(state, "Okay. I am going back to my rest pose, slowly.")

            def go() -> None:
                ok = h.go_home()
                later = self.after_home
                self.after_home = None
                if ok and later:
                    self.pending = {"kind": "confirm", "llm": True, **later}
                    self.question = "Shall I do it now?"
                    _HandsVoice(self).say("I'm back. Shall I now " + self._announce_short(later["steps"]) + "?")
                    return
                if ok and getattr(h, "interrupted", None):
                    _HandsVoice(self).say("I'm back. Say continue and I finish what I was doing.")
                    return
                _HandsVoice(self).say("I am back in my rest pose." if ok
                                      else "I could not go back to my rest pose. Please check the arm.")
            threading.Thread(target=go, name="go-home", daemon=True).start()

    def _on_step_done(self, r: Dict[str, Any]) -> None:
        if r.get("outcome") in ("done", "dropped?", "missed"):
            self.last_move = (f"moved the {r.get('color') or 'pill'} pill from the {r['hole']} hole "
                              f"to bin {r['bin']} ({r['outcome']})")
            self.last_bin = r["bin"]

    # ============================================================ rules ====
    # The Phase 1-3 rule reader: only used when the LLM is not available.
    def _rules(self, state: Dict[str, Any]) -> Dict[str, Any]:
        text = state["text"]
        state["next"] = "end"
        p = parse(text)
        if self.pending and not self.pending.get("llm") and not p.stop:
            merged = self._merge_answer(p, text)
            if merged == "cancel":
                self.pending = None
                self._say(state, "Okay, I will not do that.")
                return state
            if merged == "bad_bin":
                self._say(state, f"I have only {self.n_bins} bins. "
                                 f"Which bin, 1 to {self.n_bins}?")
                return state
            if merged:
                state["items"], state["scene"] = self.pending["items"], self.pending["scene"]
                self.pending = None
                state["intent"], state["next"] = "move", "decide"
                return state
            kept_question = self.pending                  # restored if the new sentence fails
            self.pending = None                           # a new topic: drop the old question
        else:
            kept_question = None

        if p.bye:
            state["intent"] = "stop"
            self._say(state, "Goodbye. It was nice working with you.")
            state["go_on"] = False
            return state
        if p.stop:
            self._control(state, "stop")
            return state
        result = combine(p, None, self.n_bins, self.last_bin)
        state["intent"], state["items"] = result["intent"], result["items"]
        state["trace"]["intent"] = result["intent"]

        if result["intent"] == "cancel":
            if self.hands.busy():
                self._control(state, "cancel")
            else:
                self._say(state, "Okay. Tell me what I should do next.")
        elif result["intent"] == "say":
            self._say(state, result["problem"])
            if kept_question is not None:
                self.pending = kept_question               # the earlier question is still open
        elif result["intent"] == "explain":
            self._say(state, self.last_why or "I have not moved anything yet.")
        elif result["intent"] in ("move", "describe"):
            state["next"] = "look"
        else:
            self._say(state, result["reply"] or
                      "I can move pills for you. For example, say: put the red pill in bin 2.")
        return state

    def _merge_answer(self, p: Parsed, text: str) -> Any:
        """The user answers an open question ('two', 'the left one', 'yes'). True if used."""
        items: List[Item] = self.pending["items"]
        kind = self.pending["kind"]
        if p.cancel or (p.no and kind in ("confirm", "go")):
            return "cancel"
        if p.items and any(i.color or (i.all and i.bin is not None) for i in p.items) \
                and kind != "need_color":
            return False                                  # a complete new command instead
        used = False
        bin_ = p.bins[-1] if p.bins else (p.bare if kind == "need_bin" else None)
        if kind == "need_bin" and bin_ is not None and not 1 <= bin_ <= self.n_bins:
            return "bad_bin"                              # keep the question open, ask again
        if bin_ is not None and 1 <= bin_ <= self.n_bins:
            for it in items:
                if it.bin is None:
                    it.bin, used = bin_, True
        if p.colors and kind == "need_color":
            base = items[0]
            said = {i.color: i for i in p.items if i.color}
            self.pending["items"] = items = [
                Item(color=c,
                     bin=(said[c].bin if c in said and said[c].bin is not None else base.bin),
                     where=(said[c].where if c in said and said[c].where else base.where),
                     all=bool(base.all or p.all_word or (c in said and said[c].all)))
                for c in p.colors]
            used = True
        if kind == "which_one":
            if p.all_word:
                for it in items:
                    it.all, used = True, True
            elif p.where:
                for it in items:
                    it.where, used = p.where, True
        if p.yes and kind in ("confirm", "go"):
            for it in items:
                it.confirmed = True
            self.pending["go"] = True
            used = True
        return used

    def _look(self, state: Dict[str, Any]) -> Dict[str, Any]:
        state["next"] = "end"
        # No photo and no "let me take a look": the live scene is always there. The VLM only
        # names colours OpenCV is unsure about, or every colour when asked what it sees.
        try:
            scene = self.eyes.look(vlm_all=state["intent"] == "describe")
        except Exception as exc:  # noqa: BLE001
            log.warning("Looking failed: %s", exc)
            state["trace"]["error"] = str(exc)
            self._say(state, "I cannot see the table right now. Please check the camera.")
            return state
        busy = {s["hole"] for s in self.hands.snapshot()["pending"]}
        active = self.hands.snapshot()["active"]
        if active:
            busy.add(active["hole"])
        gone = set(self.hands.recent_done()) | busy
        for h in scene.holes:                 # pills the arm is moving or will move are not free
            if h.name in gone and state["intent"] != "describe":
                h.occupied = False
        state["scene"] = scene
        state["trace"]["scene"] = scene.summary()
        if state["intent"] == "describe":
            self._say(state, scene.describe())
            return state
        state["next"] = "decide"
        return state

    def _decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        state["next"] = "end"
        scene: Scene = state["scene"]
        items: List[Item] = state["items"]
        occupied = scene.occupied()
        steps: List[Dict[str, Any]] = []

        def ask(kind: str, speech: str) -> Dict[str, Any]:
            self.pending = {"kind": kind, "items": items, "scene": scene}
            state["trace"]["asked"] = kind
            self._say(state, speech)
            return state

        def outside(color: Optional[str]) -> Optional[str]:
            spots = [s for s in getattr(scene, "spots", []) if color and s.color == color]
            if not spots:
                return None
            return (f"The {color} one is {spots[0].place()}. I can't pick it up there yet, I only learned "
                    "to pick from the holder. If you put it into a free hole, I'll take it.")

        if not occupied:
            said = next((outside(it.color) for it in items if outside(it.color)), None)
            self._say(state, said or "The pill holder is empty. There is nothing to move.")
            return state

        for it in items:
            if it.color:
                cands = [h for h in occupied if h.color == it.color]
            elif it.all:
                cands = [h for h in occupied if h.color not in it.exclude]
            elif len(occupied) == 1:
                cands = list(occupied)                    # only one pill there: that one
            else:
                seen = _join(sorted({h.color or "unknown" for h in occupied}))
                return ask("need_color", f"Which pill do you mean? I see {seen}.")
            if it.where:
                words = it.where.split()
                cands = [h for h in cands if all(w in h.name.split() for w in words)]
            if not cands and outside(it.color) and not it.where:
                self._say(state, outside(it.color) or "")
                return state
            if not cands:
                seen = _join([f"a {h.color or 'pill of unknown colour'}"
                              f"{' pill' if h.color else ''} in the {h.name} hole" for h in occupied])
                what = f"a {it.color} pill" if it.color else "a pill like that"
                if it.where:
                    what += f" in the {it.where} hole" if len(it.where.split()) == 2 \
                        else f" on the {it.where}"
                self._say(state, f"I do not see {what}. I see {seen}.")
                return state
            if len(cands) > 1 and not it.all and it.color and self.opts.get("choose_for_me", True):
                cands = cands[:1]                          # equal pills: take one (7 Dec, intuitive)
                state["chose"] = True
            if len(cands) > 1 and not it.all:
                where = _join([f"{h.name}" for h in cands])
                every = "both" if len(cands) == 2 else "all of them"
                return ask("which_one", f"I see {len(cands)} {it.color} pills, at the {where}. "
                                        f"Which one? Or say {every}.")
            if it.bin is None:
                what = f"the {it.color} pill" if it.color and len(cands) == 1 else "them"
                return ask("need_bin", f"Into which bin should I put {what}, 1 to {self.n_bins}?")
            if not 1 <= it.bin <= self.n_bins:
                self._say(state, f"There are only {self.n_bins} bins.")
                return state
            unsure = [h for h in cands if h.uncertain]
            if unsure and not it.confirmed:
                h = unsure[0]
                return ask("confirm", f"I think the pill in the {h.name} hole is {h.color}, "
                                      "but I am not fully sure. Should I move it?")
            for h in cands:
                if not any(s["hole"] == h.name for s in steps):
                    steps.append({"hole": h.name, "color": h.color, "bin": it.bin})

        # ---- safety checks before anything moves ----
        problem = self.arm.ready()
        if problem:
            self._say(state, problem)
            return state
        if len(steps) > self.n_holes:
            self._say(state, "That is more pills than I can see. Please say it again.")
            return state
        if self.opts.get("confirm_before_moving") and not (self.pending or {}).get("go") \
                and not all(i.confirmed for i in items):
            return ask("go", self._announce(steps) + " Shall I?")

        state["steps"], state["next"] = steps, "act"
        return state

    def _act(self, state: Dict[str, Any]) -> Dict[str, Any]:
        state["next"] = "end"
        if self.hands.stop_epoch != state["epoch"]:
            self._say(state, "I stopped, so I will not start that. Tell me again if you still want it.")
            return state
        self._queue(state, state["steps"], "add", state["text"])
        return state

    # ========================================================== speaking ===
    @staticmethod
    def _announce(steps: List[Dict[str, Any]], chose: bool = False) -> str:
        """The plan in one short spoken sentence (7 Dec: no scene recital - the person knows the
        table). chose = the robot picked among equal pills itself: then it says which ones."""
        if len(steps) == 1:
            s = steps[0]
            what = f"the {s['color']} one" if s.get("color") else "that pill"
            if s.get("where"):
                return f"I'll take {what} {s['where']}, into bin {s['bin']}."
            return f"I'll take {what} from the {s['hole']}, into bin {s['bin']}."
        words = {2: "two", 3: "three", 4: "four"}
        if len({s["bin"] for s in steps}) == 1 and len({s.get("color") for s in steps}) == 1:
            c = steps[0].get("color") or ""
            n = words.get(len(steps), len(steps))
            lead = "Both" if len(steps) == 2 else f"All {n}"
            return f"{lead} {c + ' ' if c else ''}pills into bin {steps[0]['bin']}." if not chose else \
                f"The {c} ones from the {_join([s['hole'] for s in steps])}, into bin {steps[0]['bin']}."
        by_bin: Dict[int, Dict[str, int]] = {}
        for s in steps:
            d = by_bin.setdefault(s["bin"], {})
            d[s.get("color") or "unknown"] = d.get(s.get("color") or "unknown", 0) + 1
        parts = []
        for bin_, colors in by_bin.items():
            if len(colors) == 1:
                (c, n), = colors.items()
                what = f"the {c} one" if n == 1 else f"two {c}" if n == 2 else f"{words.get(n, n)} {c}"
            elif all(n == 1 for n in colors.values()):
                what = _join([f"the {c}" for c in colors]) + " one"
            else:
                what = _join([(f"the {c} one" if n == 1 else f"{words.get(n, n)} {c}") for c, n in colors.items()])
            parts.append(f"{what} into bin {bin_}")
        return f"{words.get(len(steps), len(steps)).capitalize()} pills: {_join(parts)}."

    @staticmethod
    def _announce_short(steps: List[Dict[str, Any]]) -> str:
        return "do " + _join([f"the {s['color'] or 'pill'} one from the {s['hole']} into bin {s['bin']}"
                              for s in steps])

    # ---------------------------------------------------------------- log --
    def _log(self, state: Dict[str, Any]) -> None:
        if self.log_file is None:
            return
        entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "t": round(time.monotonic(), 3),
                 "turn": state["turn"], "heard": state["text"], "said": state["said"], **state["trace"]}
        try:
            with self._log_lock, open(self.log_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:
            log.warning("Could not write the log (%s).", exc)
