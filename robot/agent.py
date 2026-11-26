"""The agent: the part that decides.

One turn runs through these steps (a LangGraph graph):

    understand -> look -> decide -> act
        |           |        |
        +-----------+--------+--> answer / ask the user and wait

  understand : rule reader + LLM  -> what does the user want?
  look       : the live scene (OpenCV on every camera frame, robot/live.py);
               the VLM only names colours OpenCV is unsure about
  decide     : match the wish to the scene. Anything unclear -> ask.
               Safety checks happen here. The arm never moves on a guess.
  act        : tell the user what will happen, run the VLA, look again,
               check the result, try again once, report honestly.

Every turn is written to logs/ as one JSON line (what was heard, what was
seen, what was decided and why). That is the explainability record.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from robot.language import Item, Parsed, combine, llm_understand, parse
from robot.perception import Hole, Scene, _join

log = logging.getLogger(__name__)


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


class Agent:
    def __init__(self, cfg: Dict[str, Any], eyes: Any, arm: Any, voice: Any,
                 llm: Any = None, log_dir: Optional[Path] = None) -> None:
        self.cfg, self.eyes, self.arm, self.voice, self.llm = cfg, eyes, arm, voice, llm
        self.n_bins = int(cfg["scene"]["bins"])
        self.n_holes = len(cfg["scene"]["holes"])
        self.opts = cfg.get("agent", {})
        self.pending: Optional[Dict[str, Any]] = None     # an open question to the user
        self.last_why = ""
        self.last_move = ""
        self.last_bin: Optional[int] = None                # bin of the last move ("now the blue one")
        self.busy = False                                  # True while a sentence is handled
        self.last_heard = ""
        self.last_said = ""
        self.log_file = None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            self.log_file = log_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        self.graph = self._build_graph()

    # ============================================================ public ===
    def handle(self, text: str) -> bool:
        """Process one user sentence. Returns False when the session should end."""
        state: Dict[str, Any] = {"text": (text or "").strip(), "said": [], "trace": {}, "go_on": True}
        self.last_heard = state["text"]
        t0 = time.time()
        self.busy = True
        try:
            state = self.graph(state)
        finally:
            self.busy = False
        state["trace"]["seconds"] = round(time.time() - t0, 2)
        self._log(state)
        return bool(state["go_on"])

    def greet(self) -> None:
        text = "Hello, I am your Intuitive Robot. Tell me which pill I should move."
        live = getattr(self.eyes, "live", None)
        if live is not None:
            try:
                text += " " + live.scene(timeout=3.0).describe()
            except Exception:  # noqa: BLE001
                pass
        self.last_said = text
        self.voice.say(text)

    def log_event(self, kind: str, data: Dict[str, Any]) -> None:
        """Something that was not a user sentence (a scene change, an announcement) -> JSONL log."""
        if self.log_file is None:
            return
        entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": kind, **data}
        try:
            with open(self.log_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:
            log.warning("Could not write the log (%s).", exc)

    # ============================================================= graph ===
    def _build_graph(self):
        """LangGraph if it is installed, otherwise the same steps in plain Python."""
        steps = {"look": self._look, "decide": self._decide, "act": self._act}
        try:
            from langgraph.graph import END, StateGraph
            g = StateGraph(Turn)
            g.add_node("understand", self._understand)
            for name, fn in steps.items():
                g.add_node(name, fn)
            g.set_entry_point("understand")
            ways = {**{name: name for name in steps}, "end": END}
            for name in ("understand", *steps):
                g.add_conditional_edges(name, lambda s: s["next"], ways)
            app = g.compile()
            self.engine = "langgraph"
            return lambda state: app.invoke(state)
        except Exception as exc:  # noqa: BLE001
            log.info("LangGraph not used (%s) - running the same steps directly.", exc)
            self.engine = "plain"

            def run(state: Dict[str, Any]) -> Dict[str, Any]:
                state = self._understand(state)
                while state["next"] != "end":
                    state = steps[state["next"]](state)
                return state
            return run

    def _say(self, state: Dict[str, Any], text: str) -> None:
        state["said"].append(text)
        self.last_said = text
        self.voice.say(text)

    # ------------------------------------------------------- 1 understand --
    def _understand(self, state: Dict[str, Any]) -> Dict[str, Any]:
        text = state["text"]
        state["next"] = "end"
        if not text:
            self._say(state, "I did not hear anything. Please say it again.")
            return state
        p = parse(text)
        state["trace"]["rules"] = [i.brief() for i in p.items]

        if self.pending and not p.stop:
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

        context = f"The last thing you did: {self.last_move}." if self.last_move else ""
        heard = llm_understand(self.llm, text, self.n_holes, self.n_bins, context)
        state["trace"]["llm"] = None if heard is None else {
            "intent": heard["intent"], "moves": [i.brief() for i in heard["items"]]}
        result = combine(p, heard, self.n_bins, self.last_bin)
        state["intent"], state["items"] = result["intent"], result["items"]
        state["trace"]["intent"] = result["intent"]

        if result["intent"] == "stop":
            self._say(state, "Goodbye. It was nice working with you.")
            state["go_on"] = False
        elif result["intent"] == "cancel":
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

    # ------------------------------------------------------------- 2 look --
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
        state["scene"] = scene
        state["trace"]["scene"] = scene.summary()
        if state["intent"] == "describe":
            self._say(state, scene.describe())
            return state
        state["next"] = "decide"
        return state

    # ----------------------------------------------------------- 3 decide --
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

        if not occupied:
            self._say(state, "The pill holder is empty. There is nothing to move.")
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
            if not cands:
                seen = _join([f"a {h.color or 'pill of unknown colour'}"
                              f"{' pill' if h.color else ''} in the {h.name} hole" for h in occupied])
                what = f"a {it.color} pill" if it.color else "a pill like that"
                if it.where:
                    what += f" in the {it.where} hole" if len(it.where.split()) == 2 \
                        else f" on the {it.where}"
                self._say(state, f"I do not see {what}. I see {seen}.")
                return state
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

    @staticmethod
    def _announce(steps: List[Dict[str, Any]]) -> str:
        if len(steps) == 1:
            s = steps[0]
            return (f"I see the {s['color']} pill in the {s['hole']} hole. "
                    f"I will put it in bin {s['bin']}.")
        groups: Dict[tuple, List[str]] = {}
        for s in steps:
            groups.setdefault((s["color"], s["bin"]), []).append(s["hole"])
        words = {2: "two", 3: "three", 4: "four"}
        parts = []
        for (color, bin_), holes in groups.items():
            if len(holes) == 1:
                parts.append(f"the {color} pill to bin {bin_}")
            else:
                parts.append(f"{words.get(len(holes), len(holes))} {color} pills to bin {bin_}")
        return f"I found {len(steps)} pills. I will move {_join(parts)}."

    # -------------------------------------------------------------- 4 act --
    def _act(self, state: Dict[str, Any]) -> Dict[str, Any]:
        steps: List[Dict[str, Any]] = state["steps"]
        scene: Scene = state["scene"]
        self.last_why = (f"You said: {state['text']}. I looked at the table and saw: "
                         f"{scene.describe()} So I chose " +
                         _join([f"the {s['color']} pill in the {s['hole']} hole for bin {s['bin']}"
                                for s in steps]) + ".")
        self._say(state, "Okay. " + self._announce(steps))
        results = []
        retries = int(self.cfg["vla"].get("retries", 1))
        verify = bool(self.opts.get("verify_after_move", True))
        for n, s in enumerate(steps):
            if len(steps) > 1:
                self._say(state, f"{'First' if n == 0 else 'Next'}, the {s['color']} pill "
                                 f"in the {s['hole']} hole.")
            outcome = "unknown"
            for attempt in range(retries + 1):
                code = self.arm.move(s["color"], s["hole"], s["bin"])
                moved_at = time.monotonic()
                if code != 0:
                    outcome = "arm_error"
                    break
                if not verify:
                    outcome = "done"
                    break
                try:
                    after = self.eyes.look(          # live: pictures taken after the arm left
                        use_vlm=bool(self.opts.get("verify_with_vlm", True)), fresh_after=moved_at)
                except Exception as exc:  # noqa: BLE001
                    log.warning("Could not check the result: %s", exc)
                    outcome = "done"
                    break
                hole: Optional[Hole] = after.hole(s["hole"])
                if hole is not None and hole.occupied:
                    outcome = "missed"
                    if attempt < retries:
                        self._say(state, "I missed it. Let me try once more.")
                    continue
                seen_in_bin = (self.eyes.bin_gained(scene, after, s["bin"], s["color"])
                               if self.opts.get("verify_bin", True) else None)
                s["bin_px"] = [scene.bins.get(s["bin"], {}).get(s["color"], 0),
                               after.bins.get(s["bin"], {}).get(s["color"], 0)]  # before, after
                outcome = "dropped?" if seen_in_bin is False else "done"
                scene = after
                break
            results.append({**s, "outcome": outcome})
            self.last_move = f"moved the {s['color']} pill to bin {s['bin']} ({outcome})"
            self.last_bin = s["bin"]
            if outcome == "done":
                self._say(state, f"Done. The {s['color']} pill is in bin {s['bin']}.")
            elif outcome == "dropped?":
                self._say(state, f"The {s['color']} pill left its hole, but I cannot see it in "
                                 f"bin {s['bin']}. Please check.")
            elif outcome == "missed":
                self._say(state, f"I am sorry, I could not pick up the {s['color']} pill. "
                                 "I will stop here.")
                break
            else:
                self._say(state, "Something went wrong with the arm. Please check it.")
                break
        if len(steps) > 1 and all(r["outcome"] == "done" for r in results) and len(results) == len(steps):
            self._say(state, "All done.")
        state["trace"]["results"] = results
        state["next"] = "end"
        return state

    # ---------------------------------------------------------------- log --
    def _log(self, state: Dict[str, Any]) -> None:
        if self.log_file is None:
            return
        entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "heard": state["text"],
                 "said": state["said"], **state["trace"]}
        try:
            with open(self.log_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:
            log.warning("Could not write the log (%s).", exc)


# ============================================================ simulation ===
class SimEyes:
    """A pretend table for testing the agent without camera or robot."""

    def __init__(self, layout: Dict[str, str], uncertain: Optional[List[str]] = None) -> None:
        self.layout = dict(layout)            # hole name -> colour ("" = empty)
        self.uncertain = set(uncertain or [])
        self.bins: Dict[int, List[str]] = {}

    def look(self, use_vlm: bool = True, **_: Any) -> Scene:
        return Scene(holes=[Hole(name=n, occupied=bool(c), color=c or None,
                                 uncertain=n in self.uncertain) for n, c in self.layout.items()])

    def bin_gained(self, before: Scene, after: Scene, bin_: int, color: Optional[str]) -> Optional[bool]:
        return None


class SimArm:
    """A pretend arm: 'moves' the pill in the pretend table (SimEyes, or live.SimTable).

    move_s > 0: the move takes that long and goes through the arm phases, so the live
    view and the live detection see a "busy" arm (chat --sim with the live window).
    """

    PHASES = ("REACH", "GRASP", "CARRY", "RELEASE", "RETURN")

    def __init__(self, eyes: Any, fail_times: int = 0, move_s: float = 0.0) -> None:
        self.eyes, self.fail_times, self.moves = eyes, fail_times, []
        self.move_s = float(move_s)
        self.state: Dict[str, Any] = {"state": "idle", "phase": "", "target": ""}

    def ready(self) -> Optional[str]:
        return None

    def status(self) -> Dict[str, Any]:
        return dict(self.state)

    def busy(self) -> bool:
        return self.state.get("state") == "moving"

    def _pretend_motion(self, hole: str, bin_: int) -> None:
        self.state = {"state": "moving", "phase": "REST", "target": f"{hole} -> bin {bin_}"}
        step = self.move_s / len(self.PHASES)
        for ph in self.PHASES:
            self.state["phase"] = ph
            if hasattr(self.eyes, "arm_over"):
                self.eyes.arm_over = ph in ("REACH", "GRASP")
            time.sleep(step)

    def move(self, color: Optional[str], hole: str, bin_: int) -> int:
        self.moves.append((color, hole, bin_))
        print(f"   [simulated arm] pick {color} from {hole} -> bin {bin_}")
        try:
            if self.move_s > 0:
                self._pretend_motion(hole, bin_)
            return self._result(hole, bin_)
        finally:
            if hasattr(self.eyes, "arm_over"):
                self.eyes.arm_over = False
            self.state = {"state": "idle", "phase": "", "target": ""}

    def _result(self, hole: str, bin_: int) -> int:
        if self.fail_times > 0:
            self.fail_times -= 1
            return 0                          # arm ran, but the pill is still there
        self.eyes.bins.setdefault(bin_, []).append(self.eyes.layout.get(hole, ""))
        self.eyes.layout[hole] = ""
        return 0
