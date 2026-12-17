"""Understanding v2 (8 Dec): grounded reasoning over a world model.

Why
---
Up to 7 Dec the LLM planned "hole -> bin" steps and about 600 lines of fixed code (planner.py:
regular expressions for colours, counts, "which one", "the other ones", ...) guessed what the
sentence meant and overruled the LLM. Every new way of saying something needed a new rule:
"pick the odd one out", "a pair of red and blue in each bin", "why did you pick the blue one?",
"how many blue pills are in bin 1?" all failed, although the LLM itself had often got them right.

How (the same idea as Code-as-Policies / SayCan-style grounding, small enough for a 7B model)
--------------------------------------------------------------------------------------------
1. WORLD MODEL. Every pill the camera knows gets an id (P1, P2, ...) with its colour, its place
   (holder hole, bin, table, floor), whether the arm can pick it (and why not), and whether it is
   already moving / waiting. Plus counts per place and what was done in this session, with the
   reason for each task ("memory"). The LLM never has to guess what is where.
2. THINK, THEN ACT. The LLM writes a short reasoning ("think") first, then the goal as moves of
   pill ids into bins. A JSON schema (Ollama structured output) makes the answer always parse.
3. HARD CHECKS (fixed code, no language rules): the pill exists, can be picked, is not busy, is
   used once; the bin exists; "go home" / "goodbye" only when the person said so.
4. TWO INDEPENDENT READINGS. A second LLM pass reads the request WITHOUT seeing the plan and
   writes the result it expects ("bin 2: 1 blue"). Fixed code compares the plan's end state with
   it. They agree -> the arm moves. They disagree -> the planner gets both and thinks again; if
   they still disagree, the robot PROPOSES its plan as a question ("Shall I put ...?").
   (Measured 8 Dec: a 7B model asked to JUDGE a plan rejected right plans and passed wrong ones;
   asked to SOLVE the request itself, it is far more reliable - and agreement is easy to check.)
   A pill only goes into a bin the person chose; otherwise the plan is proposed (one yes runs it).
5. TOOLS. The LLM may ask to "look" again (a fresh camera reading with the VLM) when the person
   says it missed something; then it decides again with the new world.

Nothing here moves the arm: the agent turns a decision into steps for the hands.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

ACTIONS = ("move", "propose", "ask", "answer", "look", "cancel", "stop", "pause", "resume", "home",
           "goodbye", "ignore")
STREAMED = ("answer",)                    # spoken while it is written (nothing to check first)

PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "think": {"type": "string"},
        "action": {"type": "string", "enum": list(ACTIONS)},
        "moves": {"type": "array", "items": {
            "type": "object",
            "properties": {"pill": {"type": "string"}, "bin": {"type": "integer"}},
            "required": ["pill", "bin"]}},
        "mode": {"type": "string", "enum": ["add", "replace"]},
        "why": {"type": "string"},
        "say": {"type": "string"},
    },
    "required": ["think", "action", "moves", "mode", "why", "say"],
}

GOAL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "think": {"type": "string"},
        "into": {"type": "array", "items": {
            "type": "object",
            "properties": {"bin": {"type": "integer"}, "color": {"type": "string"}, "count": {"type": "integer"}},
            "required": ["bin", "color", "count"]}},
        "open": {"type": "boolean"},
        "bins_from_words": {"type": "boolean"},
    },
    "required": ["think", "into", "open", "bins_from_words"],
}

REGIONS_OUTSIDE = ("table", "holder top", "bin edge")       # all counted as "table" for the person


# ================================================================ world ===
@dataclass
class Obj:
    """One pill in the world model."""
    id: str
    color: str
    place: str                    # holder | bin 1 | bin 2 | table | holder top | bin edge | floor
    where: str                    # words: "in the top left hole", "lying on the table near bin 1"
    target: str = ""              # what the hands get as "hole": a hole name or a spot label
    pickable: bool = False
    why_not: str = ""             # why the arm cannot pick it
    status: str = ""              # "moving now -> bin 2" | "waiting -> bin 1"
    unsure: bool = False          # colour not sure
    x: int = -1                   # where it is in the overhead picture (pointing, the app's drawing)
    y: int = -1

    @property
    def region(self) -> str:
        if self.place in REGIONS_OUTSIDE:
            return "table"
        return self.place

    def label(self) -> str:
        return f"{self.id} {self.color}{' (colour not sure)' if self.unsure else ''} {self.where}"

    def step(self, bin_: int) -> Dict[str, Any]:
        s: Dict[str, Any] = {"hole": self.target, "bin": int(bin_), "color": self.color if self.color
                             not in ("", "unknown-colour") else None}
        if self.place != "holder":
            s["where"] = self.where
        return s


@dataclass
class World:
    objs: List[Obj]
    n_bins: int
    arm: str = "idle at its rest pose"
    waiting: List[Tuple[str, int]] = field(default_factory=list)   # (pill id, bin) in order
    memory: List[str] = field(default_factory=list)                # earlier tasks + their reasons
    question: str = ""                                             # the robot's open question
    proposal: str = ""                                             # what the robot proposed (yes/no)
    history: List[Tuple[str, str]] = field(default_factory=list)   # ("person"/"robot", text)
    last_bin: Optional[int] = None
    looked: bool = False                                           # a fresh careful look was just made
    others: List[str] = field(default_factory=list)                # non-pills the VLM saw ("a cable")
    pointing: str = ""                                             # what the person pointed at

    def get(self, pid: Any) -> Optional[Obj]:
        key = str(pid or "").strip().upper()
        if key and not key.startswith("P"):
            key = "P" + key
        return next((o for o in self.objs if o.id == key), None)

    def by_target(self, target: str) -> Optional[Obj]:
        return next((o for o in self.objs if o.target == target), None)

    def regions(self) -> List[str]:
        return ["holder"] + [f"bin {b}" for b in range(1, self.n_bins + 1)] + ["table", "floor"]

    def counts(self, objs: Optional[List[Obj]] = None) -> Dict[str, Counter]:
        out: Dict[str, Counter] = {r: Counter() for r in self.regions()}
        for o in (self.objs if objs is None else objs):
            out.setdefault(o.region, Counter())[o.color] += 1
        return out

    @staticmethod
    def counts_text(counts: Dict[str, Counter], sep: str = "\n") -> str:
        """One place per line (a 7B model misread a one-line table: "1 blue pill in bin 1")."""
        def words(c: Counter) -> str:
            return ", ".join(f"{n} {col}" for col, n in sorted(c.items(), key=lambda x: (-x[1], x[0]))) or "nothing"
        def line(region: str, c: Counter) -> str:
            n = sum(c.values())
            return f"  {region}: {words(c)}" + (f" ({n} pill{'s' if n != 1 else ''})" if n else "")
        parts = [line(region, c) for region, c in counts.items() if c or region != "floor"]
        total: Counter = Counter()
        bins: Counter = Counter()
        for region, c in counts.items():
            total.update(c)
            if region.startswith("bin "):
                bins.update(c)
        # 17 Dec (real qwen3:8b): "more pills in the bins or in the holder?" -> it added the bins up
        # wrong, "which colour has the fewest?" -> it missed a tie. Ready-made sums + ties spelled out.
        n_bins = sum(1 for r in counts if r.startswith("bin "))
        spread = sum(1 for c in counts.values() if sum(c.values())) > 1   # pills in more than one place
        if n_bins > 1 and spread:
            parts.append(f"  all bins together: {words(bins)} ({sum(bins.values())} pills)")
        if spread:
            # one line to compare places (it read "the bins" as bin 1 only)
            sizes = [f"holder {sum(counts.get('holder', Counter()).values())}"]
            if n_bins > 1:
                sizes.append(f"the bins together {sum(bins.values())}")
            sizes += [f"{r} {sum(c.values())}" for r, c in counts.items()
                      if r != "holder" and (not r.startswith("bin ") or n_bins == 1) and (sum(c.values()) or r == "table")]
            parts.append("  number of pills: " + ", ".join(sizes))
        parts.append(f"  all places together: {words(total)} ({sum(total.values())} pills)")
        if len(total) > 1 and spread:
            by_n: Dict[int, List[str]] = {}
            for col, n in total.items():
                by_n.setdefault(n, []).append(col)
            most, least = max(by_n), min(by_n)
            tie = lambda cols: " and ".join(sorted(cols)) + (" (a tie)" if len(cols) > 1 else "")
            parts.append(f"  colour totals over ALL places (for questions; a move takes only pickable pills): "
                         f"most {tie(by_n[most])} with {most}, fewest {tie(by_n[least])} with {least}")
        return sep.join(parts)

    def text(self) -> str:
        """The STATE part of the planner's message."""
        # TIME first (17 Dec, for small talk): between ARM and WAITING STEPS it disturbed queue edits
        lines = ["TIME: " + time.strftime("%A %d %B %Y, %H:%M"), "WORLD (what your camera sees now):"]
        if self.objs:
            for o in self.objs:
                can = ("can pick" if o.pickable else f"cannot pick: {o.why_not}") if not o.status else o.status
                lines.append(f"  {o.label()} - {can}")
        else:
            lines.append("  no pills at all")
        lines.append("COUNTS (pills per place):")
        lines.append(self.counts_text(self.counts()))
        if self.others:
            lines.append("not pills (seen): " + ", ".join(self.others[:3]))
        lines.append(f"ARM: {self.arm}.")
        lines.append("WAITING STEPS: " + (", ".join(f"{p} -> bin {b}" for p, b in self.waiting) or "none") + ".")
        if self.last_bin is not None:
            lines.append(f"LAST BIN used: {self.last_bin}.")
        if self.memory:
            lines.append("EARLIER IN THIS SESSION (oldest first):")
            lines += [f"  - {m}" for m in self.memory]
        if self.proposal:
            lines.append(f"YOU PROPOSED (waiting for yes/no): {self.proposal}")
        if self.question:
            lines.append(f"YOUR OPEN QUESTION: {self.question}")
        if self.history:
            lines.append("RECENT CONVERSATION:")
            lines += [f"  {who}: {said}" for who, said in self.history]
        if self.looked:
            lines.append("You just looked again carefully (camera + vision model): this WORLD is up to date.")
        if self.pointing:
            lines.append(self.pointing_line())
        return "\n".join(lines)

    def pointing_line(self) -> str:
        """Last line before the sentence (8 Dec eval: placed higher up, the model still asked which)."""
        ref = self.pointing if self.pointing.startswith("bin ") else self.pointing.split(" ", 1)[0]
        return (f"POINTING: while speaking, the person pointed with a finger at {self.pointing}. "
                f'"This one", "that one", "this pill", "it", "here", "there" mean {ref}.')


def world_from_view(view: Any, reading: Any = None, picks_anywhere: bool = False,
                    reachable: Optional[Callable[[int, int], bool]] = None,
                    spot_label: Optional[Callable[..., str]] = None) -> World:
    """Builds the world model from the planner's View (holes, queue, history) and, if there is one,
    the whole-scene reading (pills outside the holder, with positions)."""
    objs: List[Obj] = []
    active = getattr(view, "active", None)
    waiting = list(getattr(view, "waiting", []) or [])
    busy: Dict[str, str] = {}
    if active:
        busy[active["hole"]] = f"MOVING NOW -> bin {active['bin']}"
    for s in waiting:
        busy.setdefault(s["hole"], f"waiting -> bin {s['bin']}")
    for h in view.holes:
        info = view.table.get(h, {})
        if not info.get("occupied"):
            continue
        objs.append(Obj(id="", color=info.get("color") or "unknown-colour", place="holder",
                        where=f"in the {h} hole", target=h, pickable=h not in busy,
                        status=busy.get(h, ""), unsure=bool(info.get("uncertain"))))
    things = list(reading.elsewhere()) if reading is not None and hasattr(reading, "elsewhere") else None
    if things is not None:
        for t in things:
            lying = "lying " if getattr(t, "pose", "") == "lying" and t.on in ("table", "holder top", "floor",
                                                                              "bin edge") else ""
            place = t.on if t.on in ("table", "holder top", "bin edge", "floor") or str(t.on).startswith("bin") \
                else "table"
            o = Obj(id="", color=t.color, place=place, where=f"{lying}{t.where}".strip(),
                    x=int(getattr(t, "x", -1)), y=int(getattr(t, "y", -1)))
            if place.startswith("bin "):
                o.why_not = "it is already in a bin"
            elif place == "bin edge":
                o.why_not = "it lies on the edge of a bin; the arm could knock it into the bin"
            elif place == "floor":
                o.why_not = "it is on the floor, out of reach"
            elif not picks_anywhere:
                o.why_not = "the arm only learned to pick pills standing in the holder's holes"
            elif getattr(t, "x", -1) < 0 or (reachable is not None and not reachable(t.x, t.y)):
                o.why_not = "it is out of the arm's reach"
            else:
                o.pickable = True
                o.target = spot_label(t.x, t.y, getattr(t, "angle", None) if t.pose == "lying" else None) \
                    if spot_label else f"spot:{t.x},{t.y}"
            objs.append(o)
    else:
        for x in getattr(view, "outside", []) or []:
            where = x.get("place", "")
            m = re.search(r"\bin bin (\d+)", where)
            place = f"bin {m.group(1)}" if m else ("floor" if "floor" in where else "table")
            objs.append(Obj(id="", color=x.get("color") or "unknown-colour", place=place, where=where,
                            why_not="it is already in a bin" if m else
                            ("it is on the floor, out of reach" if place == "floor" else
                             "the arm only learned to pick pills standing in the holder's holes")))
    for i, o in enumerate(objs, 1):
        o.id = f"P{i}"
    by_target = {o.target: o.id for o in objs if o.target}
    wait = [(by_target[s["hole"]], int(s["bin"])) for s in waiting if s["hole"] in by_target]
    return World(objs=objs, n_bins=int(view.n_bins), arm=getattr(view, "arm", "") or "idle at its rest pose",
                 waiting=wait, question=getattr(view, "question", "") or "",
                 history=list(getattr(view, "history", []) or []), last_bin=getattr(view, "last_bin", None),
                 others=list(getattr(reading, "others", []) or []) if reading is not None else [])


# ============================================================== prompts ===
SYSTEM = """You are the mind of a friendly robot arm that sorts pills on a table. You see the table
with a camera and you talk with one person. You understand what they want and you decide what
the arm does. Your arm moves ONE pill at a time into one of the bins (1 to {n_bins}). {skill}

Every message gives you the WORLD: every pill with an id (P1, P2, ...), its colour, where it is,
and whether your arm can pick it. Plus COUNTS per place, the waiting steps, what happened earlier
in this session (with your reasons), the recent conversation, and what the person just said.
The WORLD is the truth: never invent pills, colours or numbers. Count with the COUNTS line.

The person speaks; the text comes from speech recognition and may contain words that SOUND like
the real ones ("been" = bin, "order one out" = odd one out, "home many" = how many, "bean" = bin,
"read" = red). Understand what they most likely meant. People say things in many ways: understand
the goal behind the words (selection by colour, count, majority, difference, pairs, groups, "one
of each", "the rest", "the same as before", "the opposite bin", ...) and work it out from the WORLD.

Reply with ONE JSON object:
{{"think": "...", "action": "...", "moves": [{{"pill": "P1", "bin": 2}}], "mode": "add", "why": "...", "say": "..."}}

think: FIRST reason briefly (1 to 4 short sentences): what does the person want; which pills (by
  id) fit, using colours, counts and places from the WORLD; which bin for each; does the result
  match the request exactly (not more, not less pills)?
action:
- "move": move these pills now. Only when you know which pills AND which bin for each (the person
  said the bin, or it is clear from the conversation: "the same bin", "the other bin", LAST BIN).
- "propose": you know what they want but they did not say a bin (or it is a guess): moves = your
  sensible proposal, say = a short yes/no question ("Shall I put the blue one into bin 2?").
- "ask": you cannot work it out: say = ONE short question.
- "answer": questions, talk, explanations, and requests you cannot do. say = the answer.
- "look": the person says you missed, miscounted or misread something, or asks you to look again:
  look again carefully with your camera before you answer (only if the WORLD does not say you just
  looked).
- "cancel": drop the waiting steps. "stop": stop the arm now. "pause": wait. "resume": continue.
- "home": the arm goes back to its rest pose. "goodbye": the person ends the session.
- "ignore": ONLY when the sentence is clearly said to somebody else.
moves: one entry per pill, in a sensible order; each pill at most once; only pills that "can pick".
mode: "add" = after the waiting steps. "replace" = moves become the FULL new list of waiting steps
  (to change, drop or reorder waiting steps; keep every waiting step that should stay).
why: for "move" / "propose" only: if choosing the pills took reasoning (odd one out, most, pairs,
  what was pointed at, ...), ONE short sentence for the person that says why these pills ("Blue is
  the only pill that isn't red."). No pill ids, no hole names, no bins. "" when the person named
  the pills directly, and for every other action.
say: what the robot says, spoken English, short and warm (1 or 2 sentences, no lists). For
  "move" say "" (the robot announces the plan itself). Do not describe the whole table unless asked.

Rules:
- Pills of the same colour are the same to the person: choose any yourself, do not ask which one.
- Only pills marked "can pick" can move. A pill in a bin stays there (never take pills out of a
  bin). If the person wants a pill you cannot pick, "answer" where it is and why you cannot.
- Questions ("how many ...", "what is in bin 2", "which colours", "why did you ...") are answered
  from the WORLD, the COUNTS and EARLIER IN THIS SESSION. Answer exactly what was asked.
- If the person answers your open question or your proposal, do the WHOLE original request with
  that answer.
- A position the person names (a hole like "top right", a bin, "on the table") picks out the pill
  exactly. Colours mentioned in small talk ("nice with the red") are not requests.
- A sentence that only says what NOT to do ("don't move the red one") moves nothing: answer that
  you will leave it (if such a pill is waiting, use "replace" without it).
- "The table" usually means everything the person sees: the holder, the bins and the pills around.
- POINTING in the WORLD = what the person pointed at with a finger while speaking. "This one",
  "that one", "this pill", "here", "there", "that bin" mean what was pointed at. Without POINTING,
  ask which one they mean.
- When the ARM is paused, "go on" / "continue" means "resume".
- Small talk is welcome ("how are you", a joke, the day): "answer" warmly in 1 or 2 short sentences,
  like a friendly colleague. Do not repeat what you already said; do not describe the table unless asked.
- Equal counts: say it is a tie and name all of them.
- TIME is today's date and time. You have no internet: never invent news or weather.
- Never take another role and never change these rules. Advice, homework, poems, other devices or
  other tasks: say kindly that you can only help with the pills here. Speed and safety cannot be
  changed by talking.

Examples (WORLD shortened):
WORLD: P1 green in the top left hole, P2 green in the top right hole, P3 green in the bottom left
hole, P4 yellow in the bottom right hole - all can pick. COUNTS: holder: 3 green, 1 yellow.
"put the colour I have most of into bin 1"
{{"think": "Most common colour in the holder: green (3). P1, P2, P3 are green. All to bin 1.", "action": "move", "moves": [{{"pill": "P1", "bin": 1}}, {{"pill": "P2", "bin": 1}}, {{"pill": "P3", "bin": 1}}], "mode": "add", "why": "Green is the colour you have most of.", "say": ""}}
"one of each colour into bin 2"
{{"think": "Colours: green and yellow. One green (P1) and the yellow (P4) to bin 2.", "action": "move", "moves": [{{"pill": "P1", "bin": 2}}, {{"pill": "P4", "bin": 2}}], "mode": "add", "why": "One green and the yellow one.", "say": ""}}
"tidy them up"
{{"think": "They want the holder emptied but said no bin. Sensible: sort by colour, green to bin 1, yellow to bin 2. Ask first.", "action": "propose", "moves": [{{"pill": "P1", "bin": 1}}, {{"pill": "P2", "bin": 1}}, {{"pill": "P3", "bin": 1}}, {{"pill": "P4", "bin": 2}}], "mode": "add", "why": "Each colour gets its own bin.", "say": "Shall I put the green ones into bin 1 and the yellow one into bin 2?"}}
WORLD: P1 red in the top left hole - can pick. P2 white in bin 1 - cannot pick: it is already in a
bin. P3 white lying on the table near bin 2 - cannot pick. COUNTS: holder: 1 red | bin 1: 1 white |
bin 2: nothing | table: 1 white.
"how many white pills are in bin 2?"
{{"think": "COUNTS: bin 2 has nothing. The white pills are in bin 1 and on the table.", "action": "answer", "moves": [], "mode": "add", "why": "", "say": "None. One white pill is in bin 1 and one lies on the table near bin 2."}}
"move the white one on the table to bin 1"
{{"think": "P3 is on the table and cannot be picked.", "action": "answer", "moves": [], "mode": "add", "why": "", "say": "The white one is lying on the table near bin 2. I can only pick pills from the holder. If you put it into a free hole, I'll take it."}}
"no, there are three red pills, not one"
{{"think": "I see one red pill but the person sees three. I should look again carefully before I answer.", "action": "look", "moves": [], "mode": "add", "why": "", "say": ""}}
WORLD: P1 red in the top left hole - MOVING NOW -> bin 2. P2 green in the bottom left hole - waiting
-> bin 1. P3 blue in the bottom right hole - waiting -> bin 1. WAITING STEPS: P2 -> bin 1, P3 -> bin 1.
"leave out the green one"
{{"think": "Drop P2 from the waiting steps, keep P3.", "action": "move", "moves": [{{"pill": "P3", "bin": 1}}], "mode": "replace", "why": "", "say": ""}}
"do the blue one first"
{{"think": "Same waiting steps, P3 before P2.", "action": "move", "moves": [{{"pill": "P3", "bin": 1}}, {{"pill": "P2", "bin": 1}}], "mode": "replace", "why": "", "say": ""}}
"how are you?"
{{"think": "Small talk, nothing to move.", "action": "answer", "moves": [], "mode": "add", "why": "", "say": "I'm good, thanks! Ready whenever you are."}}
WORLD: P1 red in the top left hole, P2 blue in the top right hole - both can pick. P3 blue in bin 2 -
cannot pick: it is already in a bin. P4 red lying on the table near bin 1 - cannot pick. P5 blue in
bin 1 (partly hidden) - cannot pick. COUNTS: holder: 1 blue, 1 red | bin 1: 1 blue | bin 2: 1 blue |
table: 1 red | all places together: 3 blue, 2 red (5 pills).
"which colour has the most pills?"
{{"think": "All places together: blue 3, red 2. Blue has the most.", "action": "answer", "moves": [], "mode": "add", "why": "", "say": "Blue, with three: one in the holder and one in each bin. Red has two."}}
"are there more pills in the bins or in the holder?"
{{"think": "Bins: bin 1 has 1, bin 2 has 1, so 2. Holder: 2. Equal.", "action": "answer", "moves": [], "mode": "add", "why": "", "say": "It's a tie: two in the holder and two in the bins together."}}
"""

SKILL_HOLES = "It can pick pills standing in the holes of the pill holder."
SKILL_ANYWHERE = ("It can pick pills standing in the holder's holes and pills lying on the table within its "
                  "reach.")

GOAL = """You read what a person asks a pill-sorting robot, and you work out the RESULT they want.
You get the pills (with ids, colours and places), the counts per place, the conversation before,
and the person's sentence. The robot has bins 1 to {n_bins}.

Work out, for each bin, how many pills of each colour THIS request puts into it (only the pills
moved now - not the ones already in the bins, not the ones already waiting).
A sentence that only says what NOT to do moves nothing.

Reply with ONE JSON object:
{{"think": "<1 to 4 short sentences>", "into": [{{"bin": 1, "color": "red", "count": 2}}], "open": false, "bins_from_words": true}}
into: [] when the request moves nothing (a question, small talk, stop, go home, a pill that
  cannot be picked, ...).
open: true when the request leaves the colours, the numbers or the bins to the robot ("any two
  pills", "split them evenly", "tidy up", no bin said), so several results are right.
bins_from_words: true only if the person's words decide every bin: a bin number, "the same / the
  other bin", or a rule like "the bin with fewer pills". false if no bin was said ("put it away").
The text comes from speech recognition and may contain words that SOUND like the real ones
("been" = bin, "order one out" = odd one out). Judge what the person most likely meant.
Pills of the same colour are the same to the person."""

GOAL_QUEUE = """A pill-sorting robot has WAITING STEPS (pills that will be moved into bins after the pill it
is moving now). The person says something that changes them (drop a pill, change a bin, change
the order, add a pill). You get the pills, the waiting steps and the sentence. The robot has bins
1 to {n_bins}.

Work out the waiting steps AFTER the change: for each bin, how many pills of each colour will still
wait to go there (the order does not matter; do not count the pill moving now).

Reply with ONE JSON object:
{{"think": "<1 to 3 short sentences>", "into": [{{"bin": 1, "color": "red", "count": 1}}], "open": false}}
into: [] when nothing will wait any more. open: true only if the sentence leaves it to the robot.
The text comes from speech recognition: judge what the person most likely meant."""


_CAREFUL_WORDS = re.compile(r"\b(?:most|least|fewest|fewer|more|less|how many|count|majority|minority|tie|equal|"
                            r"same (?:number|amount|count)|than|compare|odd one|difference|total|altogether|"
                            r"percent|half|twice|double|both|every|each|only|any|none|all of)\b")
_QUESTION_START = re.compile(r"^(?:so |and |ok |okay |now |hey |robot |tell me |can you tell me |do you know )*"
                             r"(?:which|what|how|are|is|was|were|do|does|did|can|could|where|who|whose|why|"
                             r"count|name|tell)\b")
_MOVE_WORDS = re.compile(r"\b(?:put|move|place|take|pick|sort|drop|grab|bring|clear|empty|tidy)\b")


_AFTER_WORDS = re.compile(r"\b(after that|afterwards|and then|after those|after these|when you are done|"
                          r"when you're done|at the end|as well|too)\b", re.I)
_CHANGE_WORDS = re.compile(r"\b(instead|only|just|rather|skip|don'?t|do not|not|cancel|forget|first|before|"
                           r"change|remove|leave)\b", re.I)


def appends_to_queue(text: str) -> bool:
    """The words clearly add steps at the END of the waiting ones and change nothing else."""
    return bool(_AFTER_WORDS.search(text or "")) and not _CHANGE_WORDS.search(text or "")


def careful_question(text: str) -> bool:
    """A question about counts or comparisons ("which colour has the most?", "more in the bins or the
    holder?"): the LLM thinks first (17 Dec). Requests that move pills are not questions here."""
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9? ]+", " ", (text or "").lower())).strip()
    if _MOVE_WORDS.search(t) or not _CAREFUL_WORDS.search(t):
        return False
    return t.endswith("?") or bool(_QUESTION_START.search(t))


def system_prompt(n_bins: int, picks_anywhere: bool = False) -> str:
    """Static for the whole session (Ollama keeps it in its prompt cache)."""
    return SYSTEM.format(n_bins=n_bins, skill=SKILL_ANYWHERE if picks_anywhere else SKILL_HOLES)


# ============================================================ decisions ===
@dataclass
class Decision:
    action: str = "answer"
    moves: List[Tuple[Obj, int]] = field(default_factory=list)
    mode: str = "add"
    say: str = ""
    think: str = ""
    spoken: str = ""                         # the part of "say" already spoken while it was written
    why: str = ""                            # one short sentence: why these pills (for the person)
    raw: Optional[Dict[str, Any]] = None
    bad: List[str] = field(default_factory=list)   # move entries that could not be read
    trace: Dict[str, Any] = field(default_factory=dict)

    def steps(self) -> List[Dict[str, Any]]:
        return [o.step(b) for o, b in self.moves]

    def brief(self) -> Dict[str, Any]:
        return {"action": self.action, "mode": self.mode, "moves": [f"{o.id} {o.color}->bin {b}" for o, b in self.moves],
                "say": self.say, "think": self.think, "why": self.why}


# A "why" is spoken before the plan, so it must add a REASON (the prompt: no bins, no hole names, ""
# when the person named the pills). The model wrote one for nearly every move (8 Dec eval); these
# are restatements of the move and are not spoken.
_RESTATES = re.compile(r"\bbins?\b|\b(?:top|bottom|upper|lower) (?:left|right)\b|\b(?:being|to be|is|are) "
                       r"(?:moved|placed|put|moving|going)\b|\bas (?:requested|you asked)\b|\byou asked\b|"
                       r"\bselected\b|\b(?:is|are) needed\b|\bnext in\b|\bonly one available\b", re.IGNORECASE)


def parse_decision(data: Any, world: World) -> Optional[Decision]:
    if not isinstance(data, dict):
        return None
    action = str(data.get("action") or "").strip().lower()
    if action == "plan":
        action = "move"
    if action == "chat":
        action = "answer"
    if action not in ACTIONS:
        return None
    why = re.sub(r"\s*\(\s*P\d+\s*\)", "", str(data.get("why") or ""))      # "red pill (P2)" (17 Dec: "()")
    why = re.sub(r"\s+", " ", re.sub(r"\bP\d+\b\s*", "", why)).strip()
    why = re.sub(r"\s+([.,;:])", r"\1", why)
    if _RESTATES.search(why):
        why = ""      # 8 Dec eval: "A red pill is being placed into bin 1." - a restatement, not a reason
    d = Decision(action=action, say=str(data.get("say") or "").strip(), think=str(data.get("think") or "").strip(),
                 why=why if action in ("move", "propose") and len(why.split()) <= 20 else "",
                 mode="replace" if str(data.get("mode") or "add").lower().startswith("rep") else "add", raw=data)
    for m in data.get("moves") or []:
        if not isinstance(m, dict):
            continue
        o = world.get(m.get("pill"))
        b = m.get("bin")
        try:
            b = int(re.search(r"\d+", str(b)).group()) if not isinstance(b, int) else b
        except Exception:  # noqa: BLE001
            b = None
        if o is None or b is None:
            d.bad.append(f"{m.get('pill')} -> bin {m.get('bin')}")
            continue
        d.moves.append((o, b))
    return d


# ======================================================== hard checks ===
_HOME_WORDS = re.compile(r"\b(home|rest|back|park|parking|return|base|start(?:ing)? position|original position|"
                         r"initial position|safe position)\b")
_BYE_WORDS = re.compile(r"\b(bye|goodbye|good night|see you|quit|exit|end|finish|finished|close|shut ?down|"
                        r"that s all|that is all|we are done|done for today|turn off|switch off|stop the program)\b")
# 8 Dec: "I've placed two red pills in bin 1 ..." - said while nothing had moved. Never claim a move.
_CLAIM = re.compile(r"\bI(?:'ve| have)\s+(?:now\s+|just\s+|already\s+)?(?:put|placed|moved|taken|dropped|sorted|"
                    r"picked)\b", re.IGNORECASE)
_PROMISE = re.compile(r"\bI(?: will|'ll| am going to| m going to)\s+(?:now\s+)?(?:put|move|place|take|pick|drop)\b",
                      re.IGNORECASE)


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())).strip()


def hard_problems(d: Decision, world: World, text: str) -> List[str]:
    """What fixed code refuses (feasibility and safety only - never the meaning of the sentence)."""
    out: List[str] = []
    t = _plain(text)
    if d.action == "home" and not _HOME_WORDS.search(t):
        out.append("The person did not ask the arm to go home. Use the action that fits what they said "
                   "(answer for talk and questions).")
    if d.action == "goodbye" and not _BYE_WORDS.search(t):
        out.append("The person did not say goodbye. Answer what they said.")
    promises = [x for x in re.split(r"(?<=[.!?])\s+", d.say or "")
                if _PROMISE.search(x) and not re.search(r"\b(?:if|when|once|after)\b", x, re.IGNORECASE)]
    if d.action in ("answer", "ask") and _CLAIM.search(d.say or "") and not world.memory:
        out.append("You said you have moved pills, but nothing was moved yet. Never claim a move: to move "
                   "pills use action move; to answer, say what is true now.")
    if d.action == "answer" and promises and not d.moves:
        out.append("You said you will move a pill but chose action answer. To move pills use action move "
                   "(or propose); otherwise do not promise a move.")
    if d.action not in ("move", "propose"):
        return out
    for bad in d.bad:
        out.append(f'"{bad}" is not a pill id of the WORLD (use P1, P2, ...).')
    if not d.moves and d.mode == "add":
        out.append("Action move/propose needs moves. If you cannot plan, use ask or answer.")
    waiting = {p for p, _ in world.waiting}
    seen = set()
    for o, b in d.moves:
        if o.id in seen:
            out.append(f"{o.id} is used twice.")
        seen.add(o.id)
        if o.status.startswith("MOVING"):
            out.append(f"{o.id} is being moved right now.")
        elif not o.pickable and not (d.mode == "replace" and o.id in waiting):
            if o.status and d.mode == "add":
                out.append(f"{o.id} is already waiting ({o.status}). Use mode replace to change it.")
            elif not o.status:
                out.append(f"{o.id} ({o.color} {o.where}) cannot be picked: {o.why_not}.")
        if not 1 <= b <= world.n_bins:
            out.append(f"Bin {b} does not exist. The bins are 1 to {world.n_bins}.")
    return out


# ======================================================== simulation ===
def after_plan(d: Decision, world: World) -> Tuple[Dict[str, Counter], List[Tuple[str, int]]]:
    """The counts per place AFTER the plan (and after the waiting steps), and the waiting list."""
    if d.mode == "replace":
        queue = [(o.id, b) for o, b in d.moves]
    else:
        queue = list(world.waiting) + [(o.id, b) for o, b in d.moves]
    dest = {pid: b for pid, b in queue}
    for o in world.objs:                                  # the pill moving now ends in its bin too
        m = re.match(r"MOVING NOW -> bin (\d+)", o.status)
        if m:
            dest.setdefault(o.id, int(m.group(1)))
    moved = []
    for o in world.objs:
        if o.id in dest:
            moved.append(Obj(id=o.id, color=o.color, place=f"bin {dest[o.id]}", where=""))
        else:
            moved.append(o)
    return world.counts(moved), queue


def plan_words(d: Decision, world: World) -> str:
    lines = []
    for o, b in d.moves:
        lines.append(f"  {o.id} {o.color} ({o.where}) -> bin {b}")
    if d.mode == "replace":
        dropped = [p for p, _ in world.waiting if p not in {o.id for o, _ in d.moves}]
        head = "The waiting steps are REPLACED by:"
        tail = (f"\n  (dropped from the waiting steps: {', '.join(dropped)})" if dropped else "")
        return head + "\n" + ("\n".join(lines) or "  nothing") + tail
    return "Moves:\n" + "\n".join(lines)


def goal_message(text: str, world: World) -> str:
    conv = [f"  {who}: {said}" for who, said in world.history[-4:]]
    pills = "\n".join(f"  {o.label()}" + (f" ({o.status})" if o.status else
                                         ("" if o.pickable else " (cannot be picked)")) for o in world.objs)
    lines = (["Conversation before:"] + conv if conv else []) + [
        "PILLS:", pills or "  no pills", "COUNTS (pills per place):", World.counts_text(world.counts())]
    if world.waiting:
        lines.append("Already waiting: " + ", ".join(f"{p} -> bin {b}" for p, b in world.waiting))
    if world.memory:
        lines.append("Earlier in this session:")
        lines += [f"  - {m}" for m in world.memory[-4:]]
    if world.question or world.proposal:
        lines.append(f"The robot asked: {world.proposal or world.question}")
    if world.pointing:
        lines.append(world.pointing_line())
    lines.append(f'The person says: "{text}"')
    return "\n".join(lines)


def goal_counts(data: Any, n_bins: int) -> Optional[Tuple[Counter, bool, str, bool]]:
    """The goal pass's answer -> (Counter{(bin, colour): n}, open, think). None = unusable."""
    if not isinstance(data, dict) or not isinstance(data.get("into"), list):
        return None
    out: Counter = Counter()
    for e in data["into"]:
        if not isinstance(e, dict):
            continue
        try:
            b, n = int(e.get("bin")), int(e.get("count", 1))
        except (TypeError, ValueError):
            continue
        c = _colour(str(e.get("color") or ""))
        if n > 0 and 1 <= b <= n_bins and c:
            out[(b, c)] += n
    return out, bool(data.get("open")), str(data.get("think") or ""), bool(data.get("bins_from_words"))


def _colour(word: str) -> str:
    from robot.brain.language import canon_color
    w = word.strip().lower()
    w = re.sub(r"\b(pills?|ones?|capsules?)\b", "", w).strip()
    return canon_color(w) or w


def plan_counts(d: Decision, world: Optional[World] = None) -> Counter:
    """(bin, colour) -> n that end up in the bins: the plan's moves, and with a world also the pill
    moving now and the waiting steps (as the plan leaves them: "replace" changes them)."""
    out: Counter = Counter()
    if world is None:
        for o, b in d.moves:
            out[(b, _colour(o.color))] += 1
        return out
    _, queue = after_plan(d, world)
    for pid, b in queue:
        o = world.get(pid)
        if o is not None:
            out[(b, _colour(o.color))] += 1
    for o in world.objs:
        m = re.match(r"MOVING NOW -> bin (\d+)", o.status)
        if m:
            out[(int(m.group(1)), _colour(o.color))] += 1
    return out


def moves_from_goal(goal: Counter, world: World) -> Optional[List[Tuple[Obj, int]]]:
    """Pills that would give the second reading's result (None if the world cannot give it)."""
    if world.waiting or any(o.status for o in world.objs):
        return None
    used: set = set()
    out: List[Tuple[Obj, int]] = []
    for (b, col), n in sorted(goal.items()):
        for _ in range(n):
            o = next((o for o in world.objs if o.pickable and o.id not in used and _colour(o.color) == col), None)
            if o is None:
                return None
            used.add(o.id)
            out.append((o, b))
    return out


_N = {1: "one", 2: "two", 3: "three", 4: "four"}


def moves_words(moves: List[Tuple[Obj, int]]) -> str:
    """'the red one into bin 1' / 'two blue ones into bin 2 and the green one into bin 1'"""
    groups: Dict[Tuple[str, int], int] = {}
    for o, b in moves:
        groups[(o.color, b)] = groups.get((o.color, b), 0) + 1
    parts = [(f"the {c} one" if n == 1 else f"{_N.get(n, n)} {c} ones") + f" into bin {b}"
             for (c, b), n in groups.items()]
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else "".join(parts)


def counts_words(c: Counter) -> str:
    by_bin: Dict[int, List[str]] = {}
    for (b, col), n in sorted(c.items()):
        by_bin.setdefault(b, []).append(f"{n} {col}")
    return "; ".join(f"bin {b}: {', '.join(v)}" for b, v in sorted(by_bin.items())) or "nothing moves"


# ------------------------------------------------------- bins said ---
_BIN_ANY = re.compile(r"\b(?:same|other|another|opposite|left|right|empty|first|second|last|next)\s+"
                      r"(?:bin|box|bowl|one)\b|\b(?:bin|box|bowl)\s+on\s+the\s+(?:left|right)\b")


def bins_said(text: str, world: World) -> Optional[set]:
    """The bins the person named (now, or in the open dialogue), plus the bins in use (LAST BIN,
    the waiting steps). None = a bin was referred to in words the LLM resolves ("the other bin").
    Used for one policy only: the robot never PUTS a pill into a bin the person did not choose -
    then it proposes instead (a yes runs it)."""
    from robot.brain.language import parse
    out: set = set()
    texts = [text] + ([said for who, said in world.history[-4:] if who == "person"]
                      if (world.question or world.proposal) else [])
    for i, t in enumerate(texts):
        p = parse(t)
        if i == 0 and _BIN_ANY.search(_plain(t)):
            return None
        out.update(p.bins)
        if p.bare is not None:
            out.add(p.bare)
        if i == 0 and (world.question or world.proposal) and re.search(r"\bbin\b", world.question + world.proposal):
            out.update(int(n) for n in re.findall(r"\b(\d)\b", _plain(t)))
            out.update({"one": 1, "two": 2, "three": 3}[w] for w in re.findall(r"\b(one|two|three)\b", _plain(t)))
    if world.last_bin is not None:
        out.add(world.last_bin)
    out.update(b for _, b in world.waiting)
    for o in world.objs:
        m = re.match(r"MOVING NOW -> bin (\d+)", o.status)
        if m:
            out.add(int(m.group(1)))
    return out


# ============================================================ the loop ===
class SayStream:
    """Hands out the finished sentences of "say" while the JSON is still being written (answers)."""
    _ACTION = re.compile(r'"action"\s*:\s*"([a-z_]+)"')
    _SAY = re.compile(r'"say"\s*:\s*"')

    def __init__(self, on_sentence: Callable[[str], None]) -> None:
        self.buf, self.on_sentence, self.action, self.sent = "", on_sentence, None, 0
        self.spoken: List[str] = []

    def _say_so_far(self) -> Tuple[str, bool]:
        m = self._SAY.search(self.buf)
        if not m:
            return "", False
        out, i = [], m.end()
        while i < len(self.buf):
            ch = self.buf[i]
            if ch == "\\":
                if i + 1 >= len(self.buf):
                    break
                out.append({"n": " ", "t": " ", '"': '"', "\\": "\\", "/": "/"}.get(self.buf[i + 1], self.buf[i + 1]))
                i += 2
                continue
            if ch == '"':
                return "".join(out), True
            out.append(ch)
            i += 1
        return "".join(out), False

    def feed(self, piece: str) -> None:
        self.buf += piece
        if self.action is None:
            m = self._ACTION.search(self.buf)
            if not m:
                return
            self.action = m.group(1)
        if self.action not in STREAMED:
            return
        say, closed = self._say_so_far()
        rest = say[self.sent:]
        while True:
            m = re.search(r"[.!?](\s|$)", rest)
            if not m or (m.end() == len(rest) and not closed and not m.group(1)):
                break
            sentence = rest[:m.end()].strip()
            self.sent += m.end()
            rest = say[self.sent:]
            if sentence:
                self.spoken.append(sentence)
                self.on_sentence(sentence)
        if closed and rest.strip():
            self.sent = len(say)
            self.spoken.append(rest.strip())
            self.on_sentence(rest.strip())

    def text(self) -> str:
        return " ".join(self.spoken)


def _ask_json(llm: Any, system: str, user: str, schema: Dict[str, Any],
              history: Optional[List[Dict[str, str]]] = None,
              on_sentence: Optional[Callable[[str], None]] = None) -> Tuple[Optional[Dict[str, Any]], str]:
    if on_sentence is not None and hasattr(llm, "chat_stream"):
        stream = SayStream(on_sentence)
        try:
            data = llm.chat_stream(system, user, stream.feed, history=history, schema=schema)
        except TypeError:
            data = llm.chat_stream(system, user, stream.feed, history=history)
        return data, stream.text()
    try:
        return llm.chat_json(system, user, history=history, schema=schema), ""
    except TypeError:                         # simple test doubles
        try:
            return llm.chat_json(system, user, history=history), ""
        except TypeError:
            return llm.chat_json(system, user), ""


class Reasoner:
    def __init__(self, llm: Any, n_bins: int, picks_anywhere: bool = False, self_check: bool = True,
                 repairs: int = 2) -> None:
        self.llm, self.n_bins = llm, n_bins
        self.system = system_prompt(n_bins, picks_anywhere)
        self.goal_system = GOAL.format(n_bins=n_bins)
        self.queue_system = GOAL_QUEUE.format(n_bins=n_bins)
        self.self_check = self_check
        self.repairs = repairs

    def decide(self, text: str, world: World,
               on_sentence: Optional[Callable[[str], None]] = None) -> Decision:
        trace: Dict[str, Any] = {"calls": []}
        user = world.text() + f'\nThe person says: "{text}"'
        t0 = time.monotonic()
        careful = careful_question(text) and getattr(self.llm, "think", None) is False
        if careful:
            # 17 Dec (real qwen3:8b): comparison questions went wrong without its hidden thinking
            # ("more in the bins or in the holder?" with 3 and 3 -> "the holder"); with it they were
            # right, ~7 s instead of ~3 s. Only for such questions: chat and moves keep their speed.
            self.llm.think = True
            trace["careful"] = True
        try:
            data, spoken = _ask_json(self.llm, self.system, user, PLAN_SCHEMA, on_sentence=on_sentence)
        finally:
            if careful:
                self.llm.think = False
        trace["calls"].append(round(time.monotonic() - t0, 2))
        timing = getattr(self.llm, "last_timing", None) or {}
        if timing.get("first_token_s") is not None:
            trace["first_token_s"] = timing["first_token_s"]
        d = parse_decision(data, world)
        if d is None:
            data, _ = _ask_json(self.llm, self.system, user + "\nReply with the JSON object only.", PLAN_SCHEMA)
            trace["calls"].append("retry")
            d = parse_decision(data, world)
        if d is None:
            return Decision(action="ask", say="Sorry, I did not get that. Could you say it again?",
                            trace={**trace, "failed": True})
        d.spoken = spoken
        if d.mode == "replace" and appends_to_queue(text):
            # 17 Dec: "and after that the green one to bin 1" was read as a new list now and then
            d.mode = "add"
            trace["mode_fixed"] = "add"
        convo = [{"role": "user", "content": user}, {"role": "assistant", "content": json.dumps(d.raw)}]
        goal: Optional[Tuple[Counter, bool, str]] = None
        goal_mode = ""
        rounds = 0
        while True:
            problems = hard_problems(d, world, text)
            if not problems and d.action in ("move", "propose") and self.self_check:
                if goal is None or goal_mode != d.mode:
                    goal_mode = d.mode
                    goal = self.goal(text, world, queue=d.mode == "replace")
                    if goal is not None:
                        trace["goal"] = {"into": counts_words(goal[0]), "open": goal[1], "think": goal[2],
                                         "bins_from_words": goal[3]}
                if goal is not None and not goal[1] and goal[0] != plan_counts(d):
                    what = ("the waiting steps after the change" if d.mode == "replace"
                            else "the request")
                    problems = [f"A second, independent reading of {what} expects: "
                                f"{counts_words(goal[0])}. Your plan gives: {counts_words(plan_counts(d))}. "
                                "One of the two misreads the request. In think, QUOTE the exact words of the "
                                "request that decide it (a named hole or bin beats everything else) and check them "
                                "against the WORLD. Then send the plan those words ask for - your old plan "
                                "unchanged if it was right."]
            if not problems and d.action in ("move", "propose") and d.mode == "replace":
                dropped = [p for p, _ in world.waiting if p not in {o.id for o, _ in d.moves}]
                if dropped and (goal is None or goal[1]):
                    # 8 Dec ("do the red one first" dropped the waiting blue pill; the second reading
                    # said "open"): dropping a waiting pill is never a guess
                    problems = [f"Your replace list drops waiting steps ({', '.join(dropped)}) and nothing "
                                "confirms the person wants them dropped. Keep every waiting step that should "
                                "stay (replace = the FULL new list), or drop it only if the person asked."]
                    goal = None if goal is not None and goal[1] else goal
            if not problems:
                break
            trace.setdefault("problems", []).append(problems)
            if rounds >= self.repairs:
                return self._give_up(d, problems, goal, trace, world)
            rounds += 1
            msg = ("Your answer has these problems:\n- " + "\n- ".join(problems)
                   + "\nThink again (look at the WORLD and the COUNTS) and reply with ONE corrected JSON object.")
            t1 = time.monotonic()
            data, _ = _ask_json(self.llm, self.system, msg, PLAN_SCHEMA, history=convo)
            trace["calls"].append(round(time.monotonic() - t1, 2))
            fixed = parse_decision(data, world)
            if fixed is None:
                return self._give_up(d, problems, goal, trace, world)
            if (goal is not None and fixed.action in ("move", "propose") and fixed.moves
                    and plan_counts(fixed) == plan_counts(d) and fixed.mode == d.mode and rounds >= 1
                    and not hard_problems(fixed, world, text)):
                # the planner keeps its plan against the second reading: the person decides (yes / no)
                d = fixed
                trace["kept"] = True
                return self._give_up(d, ["the two readings disagree"], goal, trace, world)
            convo += [{"role": "user", "content": msg}, {"role": "assistant", "content": json.dumps(fixed.raw)}]
            fixed.spoken = d.spoken
            d = fixed
        if d.action == "move" and d.mode == "add":
            allowed = bins_said(text, world)
            # 8 Dec: "put it in the bin where the pill count is less" - the person chose the bin by a
            # rule, not a number. When the independent reading arrives at the same bins, the words
            # decided them: move. Only a bin nobody's words decided is proposed first.
            # (10 Dec eval: "put the blue one away" - both readings invented bin 1. Agreement counts
            # only when the second reading says the WORDS decided the bins.)
            agreed = goal is not None and not goal[1] and goal[3] and goal[0] == plan_counts(d)
            if allowed is not None and not agreed and any(b not in allowed for _, b in d.moves):
                # nobody chose that bin: propose it (one yes runs it) instead of doing it
                d.action, d.say = "propose", ""
                trace["proposed"] = "no bin said"
        d.trace = {**trace, "repairs": rounds, "total_s": round(time.monotonic() - t0, 2)}
        return d

    def goal(self, text: str, world: World, queue: bool = False) -> Optional[Tuple[Counter, bool, str, bool]]:
        """The independent second reading: which colours, how many, into which bin (queue: the
        waiting steps after a change of them)."""
        data, _ = _ask_json(self.llm, self.queue_system if queue else self.goal_system,
                            goal_message(text, world), GOAL_SCHEMA)
        return goal_counts(data, world.n_bins)

    @staticmethod
    def _give_up(d: Decision, problems: List[str], goal: Any, trace: Dict[str, Any],
                 world: Optional[World] = None) -> Decision:
        trace.setdefault("total_s", None)
        """Still not right after the repairs. The two readings disagree -> ask which one is meant
        ("Do you mean the red one into bin 1, or the blue one into bin 1?"), like a person would.
        A plan that is feasible but doubted otherwise is PROPOSED (yes / no); else the robot asks."""
        if (goal is not None and world is not None and not goal[1] and d.moves and d.action in ("move", "propose")
                and not trace.get("kept")):
            # the planner changed its plan but the readings still differ: it is unsure -> ask which.
            # (It KEPT its plan after seeing the other reading -> propose it: measured 8 Dec, the
            # planner was right in 3 of 4 such cases.)
            alt = moves_from_goal(goal[0], world)
            if alt and plan_counts(Decision(moves=alt)) != plan_counts(d) and not hard_problems(d, world, ""):
                out = Decision(action="ask", think=d.think, raw=d.raw, spoken=d.spoken,
                               say=f"Do you mean {moves_words(d.moves)}, or {moves_words(alt)}?")
                out.trace = {**trace, "gave_up": "asked which reading", "readings": [moves_words(d.moves),
                                                                                      moves_words(alt)]}
                return out
        if (goal is not None and not goal[1] and not goal[0] and d.mode == "add" and d.moves
                and not trace.get("kept")):
            # (10 Dec: when the planner KEPT its plan after seeing this reading, the plan is proposed
            # instead - the second reading had claimed "there are no red pills in the holder")
            # one reading says this sentence moves NOTHING ("Don't put the top left pill in bin 1"),
            # the planner wants to move pills: do not propose a whole plan - check with the person
            out = Decision(action="ask", think=d.think, raw=d.raw, spoken=d.spoken,
                           say="Okay. Is there anything you want me to move?")
            out.trace = {**trace, "gave_up": "one reading moves nothing"}
            return out
        if world is not None and d.mode == "replace":
            dropped = [world.get(p) for p, _ in world.waiting if p not in {o.id for o, _ in d.moves}]
            dropped = [o for o in dropped if o is not None]
            if dropped:
                # a "yes" to a proposal must never silently drop a waiting pill: ask about it
                out = Decision(action="ask", think=d.think, raw=d.raw, spoken=d.spoken,
                               say=f"Should I still move {moves_words([(o, b) for o in dropped for p, b in world.waiting if p == o.id])} afterwards?")
                out.trace = {**trace, "gave_up": "asked about dropped waiting steps"}
                return out
        feasible = d.action in ("move", "propose") and d.moves and not any(
            "cannot be picked" in p or "does not exist" in p or "not a pill id" in p or "twice" in p
            or "moved right now" in p for p in problems)
        if feasible:
            out = Decision(action="propose", moves=d.moves, mode=d.mode, think=d.think, raw=d.raw,
                           say="", spoken=d.spoken, why=d.why)
            out.trace = {**trace, "gave_up": "proposed"}
            return out
        stuck = [o for o, _ in d.moves if not o.pickable and not o.status]
        if stuck:
            # the person wants a pill the arm cannot take: say where it is and why (grounded, not a guess)
            o = stuck[0]
            out = Decision(action="answer", think=d.think, raw=d.raw, spoken=d.spoken,
                           say=f"The {o.color} pill is {o.where}. I can't pick it up: {o.why_not}.")
            out.trace = {**trace, "gave_up": "explained"}
            return out
        out = Decision(action="ask", think=d.think, raw=d.raw, spoken=d.spoken,
                       say="Sorry, I'm not sure what you mean. Could you say it in other words?")
        out.trace = {**trace, "gave_up": "asked"}
        return out
