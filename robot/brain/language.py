"""Understand a spoken sentence.

Two independent readers look at every sentence:
  1. A rule reader (this file) - fixed patterns, always gives the same answer.
  2. The LLM (Ollama) - understands free wording.
`combine()` joins them. If both found a colour or a bin and they do not agree,
the robot does not move and asks the user to repeat.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------- colours ---
BASIC_COLORS = ["red", "blue", "green", "black", "white", "yellow", "orange",
                "purple", "pink", "grey", "brown"]
_SYNONYMS = {
    "gray": "grey", "silver": "grey", "violet": "purple", "lilac": "purple",
    "navy": "blue", "cyan": "blue", "azure": "blue", "turquoise": "blue",
    "crimson": "red", "scarlet": "red", "maroon": "red", "lime": "green",
    "olive": "green", "magenta": "pink", "golden": "yellow", "gold": "yellow",
    "dark": "black", "beige": "white", "cream": "white",
}
_COLOR_RE = "|".join(sorted(BASIC_COLORS + list(_SYNONYMS), key=len, reverse=True))


def canon_color(word: Optional[str]) -> Optional[str]:
    """'Crimson' -> 'red', 'light blue' -> 'blue'. Unknown words are kept."""
    if not word:
        return None
    w = str(word).lower().strip()
    if w in ("none", "null", "unknown", "any", ""):
        return None
    for token in reversed(re.findall(r"[a-z]+", w)):
        if token in BASIC_COLORS:
            return token
        if token in _SYNONYMS:
            return _SYNONYMS[token]
    return w


# ---------------------------------------------------------------- numbers ---
_NUM = {"1": 1, "one": 1, "first": 1, "1st": 1, "2": 2, "two": 2, "second": 2, "2nd": 2,
        "3": 3, "three": 3, "third": 3, "3rd": 3, "4": 4, "four": 4, "fourth": 4, "4th": 4}
_HOMOPHONES = {"won": 1, "to": 2, "too": 2, "tree": 3, "for": 4}
_NUM_RE = "|".join(sorted(_NUM, key=len, reverse=True))
_BIN_WORDS = r"(?:bin|bins|been|ben|bean|pin|box|container|basket|tray)"

_STOP_RE = re.compile(r"\b(stop|quit|exit|goodbye|good bye|bye|shut ?down)\b")
# Phase 4: "stop" stops the ARM; only these end the session.
_BYE_RE = re.compile(r"\b(quit|exit|goodbye|good bye|bye|bye bye|shut ?down)\b")
_CANCEL_RE = re.compile(r"\b(cancel|never ?mind|forget it|abort)\b")
_YES_RE = re.compile(r"^(yes|yeah|yep|yup|sure|ok|okay|go ahead|do it|correct|please do|go on|"
                     r"that s right|that is right)\b")
_NO_RE = re.compile(r"^(no|nope|don t|do not|wrong|negative)\b")
_DESCRIBE_RE = re.compile(r"what (do|can) you see|what s on|what is on|what is in|describe|"
                          r"which pills|what pills|which colou?rs|what colou?rs|how many pills|"
                          r"look at the (table|holder|scene)|what s there|what is there")
_EXPLAIN_RE = re.compile(r"\bwhy\b|explain (that|yourself|your|it)")
_ALL_RE = re.compile(r"\b(all|every|everything|each|both)\b")
_EXCEPT_RE = re.compile(r"\b(except|but not|apart from|other than|excluding)\b")
_MOVE_RE = re.compile(r"\b(pick|put|place|move|take|grab|drop|sort|bring|remove|clear|tidy|"
                      r"get|throw|transfer)\b")
_PILL_RE = re.compile(r"\b(pill|pills|capsule|capsules|tablet|tablets|one|ones|it|them)\b")
_SPLIT_RE = re.compile(r"\b(?:and then|after that|then|and|also)\b|,")


@dataclass
class Item:
    """One thing the user wants moved."""
    color: Optional[str] = None      # None = not said
    bin: Optional[int] = None
    all: bool = False                # "all red pills", "everything"
    exclude: List[str] = field(default_factory=list)
    where: Optional[str] = None      # "left", "top right", ...
    confirmed: bool = False

    def brief(self) -> str:
        what = ("all " if self.all else "") + (self.color or "pill")
        return f"{what}->bin {self.bin}"


@dataclass
class Parsed:
    items: List[Item] = field(default_factory=list)
    colors: List[str] = field(default_factory=list)
    bins: List[int] = field(default_factory=list)       # every bin number that was said
    bare: Optional[int] = None                          # the answer was just a number
    where: Optional[str] = None
    all_word: bool = False
    yes: bool = False
    no: bool = False
    stop: bool = False
    bye: bool = False               # ends the session ("goodbye", "quit"); "stop" alone does not
    cancel: bool = False
    describe: bool = False
    explain: bool = False
    bin_hint: bool = False          # the sentence points at a bin ("bin", "same", "left", ...)


_BIN_HINT_RE = re.compile(rf"\b(?:{_BIN_WORDS}|same|again|there|too|also|other)\b")


def normalise(text: str) -> str:
    t = text.lower().replace("-", " ")
    t = re.sub(r"[.;:!?]", " , ", t)
    t = re.sub(r"[^a-z0-9, ]+", " ", t)
    # speech-to-text slips, only in a safe context
    t = re.sub(r"\bread(?= (?:pill|one|capsule|tablet)\b)", "red", t)
    t = re.sub(r"\bblew(?= (?:pill|one|capsule|tablet)\b)", "blue", t)
    t = re.sub(r"\b(?:wight|wite)\b", "white", t)
    return re.sub(r"\s+", " ", t).strip(" ,")


def _bin_in(text: str) -> Optional[int]:
    m = re.search(rf"\b{_BIN_WORDS}\s+(?:number\s+|no\s+)?({_NUM_RE})\b", text)
    if m:
        return _NUM[m.group(1)]
    m = re.search(rf"\b({_NUM_RE})\s+{_BIN_WORDS}\b", text)
    if m:
        return _NUM[m.group(1)]
    m = re.search(rf"\b{_BIN_WORDS}\s+({'|'.join(_HOMOPHONES)})(?=$| ,| and\b| then\b| please\b)", text)
    if m:
        return _HOMOPHONES[m.group(1)]
    return None


def _where_in(text: str) -> Optional[str]:
    t = re.sub(r"\b(all right|alright|right now|right away|that s right|that is right)\b", " ", text)
    vert = re.search(r"\b(top|upper|bottom|lower)\b", t)
    hor = re.search(r"\b(left|right)\b", t)
    parts = []
    if vert:
        parts.append("top" if vert.group(1) in ("top", "upper") else "bottom")
    if hor:
        parts.append(hor.group(1))
    return " ".join(parts) or None


def parse(text: str) -> Parsed:
    t = normalise(text)
    p = Parsed(stop=bool(_STOP_RE.search(t)), bye=bool(_BYE_RE.search(t)), cancel=bool(_CANCEL_RE.search(t)),
               yes=bool(_YES_RE.search(t)), no=bool(_NO_RE.search(t)),
               describe=bool(_DESCRIBE_RE.search(t)), explain=bool(_EXPLAIN_RE.search(t)),
               all_word=bool(_ALL_RE.search(t)), where=_where_in(t))

    # "... except the black one"
    main, exclude = t, []
    m = _EXCEPT_RE.search(t)
    if m:
        main = t[:m.start()]
        exclude = [canon_color(c) for c in re.findall(rf"\b({_COLOR_RE})\b", t[m.end():])]

    sequence: List[Any] = []          # Items and bare bin numbers, in spoken order
    for clause in _SPLIT_RE.split(main):
        clause = clause.strip()
        if not clause:
            continue
        found = list(re.finditer(rf"\b({_COLOR_RE})\b", clause))
        colors = [canon_color(c.group(1)) for c in found]
        # "the red pills" (plural) = every red pill, like "all red pills"
        plural = {canon_color(c.group(1)) for c in found
                  if re.match(r"\s+(?:pills|capsules|tablets|ones)\b", clause[c.end():])}
        bin_ = _bin_in(clause)
        is_all = bool(_ALL_RE.search(clause))
        where = _where_in(clause)
        if bin_ is not None:
            p.bins.append(bin_)
        if colors:
            for c in colors:
                sequence.append(Item(color=c, bin=bin_, all=is_all or c in plural, where=where))
                p.colors.append(c)
        elif is_all and (_PILL_RE.search(clause) or _MOVE_RE.search(clause)
                         or "everything" in clause):
            sequence.append(Item(all=True, bin=bin_, exclude=list(exclude)))
        elif bin_ is not None:
            sequence.append(bin_)
    if m:                                  # "... except the black one in bin 2"
        tail_bin = _bin_in(t[m.end():])
        if tail_bin is not None:
            p.bins.append(tail_bin)
            sequence.append(tail_bin)

    # "the red and the blue pill in bin 1": red has no bin of its own -> take the next one
    nxt = None
    for entry in reversed(sequence):
        if isinstance(entry, int):
            nxt = entry
        elif entry.bin is None:
            entry.bin = nxt
        else:
            nxt = entry.bin
    prev = None
    for entry in sequence:
        if isinstance(entry, Item):
            if entry.bin is None:
                entry.bin = prev
            prev = entry.bin
    p.items = [e for e in sequence if isinstance(e, Item)]

    # "pick the pill and put it in bin 1" - no colour said
    if not p.items and not p.describe and _MOVE_RE.search(main) and (
            _PILL_RE.search(main) or p.bins):
        p.items = [Item(bin=p.bins[-1] if p.bins else None, where=p.where)]

    words = [w for w in t.replace(",", " ").split()
             if w not in ("the", "bin", "number", "please", "in", "into", "a", "um", "uh")]
    if len(words) == 1:
        p.bare = _NUM.get(words[0], _HOMOPHONES.get(words[0]))
    # "bottom left" is a hole; a lone "left"/"right" may mean a bin side
    p.bin_hint = bool(p.bins or p.bare or _BIN_HINT_RE.search(t) or p.where in ("left", "right"))
    return p


# ------------------------------------------------------------------- LLM ---
SYSTEM_PROMPT = """You are the language-understanding part of a robot arm that sorts pills.
On the table is a pill holder with {n_holes} holes and {n_bins} bins numbered 1 to {n_bins}.
Pills are told apart by their COLOUR. The user speaks to the robot.
{context}
Read the user's sentence and reply with ONE JSON object and nothing else:
{{"intent": "move" | "describe" | "stop" | "cancel" | "chat",
  "moves": [{{"color": "<colour word or null>", "all": true|false,
             "except": ["<colour>", ...], "bin": <1-{n_bins} or null>}}],
  "reply": "<one short, warm spoken sentence>"}}
Rules:
- "move": the user wants one or more pills put into a bin. One entry in "moves" per colour.
  Fill "color" and "bin" ONLY with what the user said or clearly referred to. Never guess a bin.
  "all": true when the user wants every pill (or every pill of that colour) moved.
  "everything except black" -> {{"color": null, "all": true, "except": ["black"]}}.
- "describe": the user asks what you see on the table.
- "stop": the user ends the session. "cancel": the user takes back the last request.
- "chat": anything else. Answer briefly in "reply". You can only see the table and move
  pills from the holder into the bins. Politely say so if asked for anything else."""


def llm_understand(llm: Any, text: str, n_holes: int, n_bins: int,
                   context: str = "") -> Optional[Dict[str, Any]]:
    if llm is None:
        return None
    system = SYSTEM_PROMPT.format(n_holes=n_holes, n_bins=n_bins,
                                  context=("Context: " + context) if context else "")
    data = llm.chat_json(system, text)
    if not isinstance(data, dict):
        return None
    moves = []
    for m in data.get("moves") or []:
        if not isinstance(m, dict):
            continue
        try:
            bin_ = int(m.get("bin")) if m.get("bin") is not None else None
        except (TypeError, ValueError):
            bin_ = None
        moves.append(Item(color=canon_color(m.get("color")), bin=bin_,
                          all=bool(m.get("all")),
                          exclude=[c for c in (canon_color(x) for x in (m.get("except") or [])) if c]))
    return {"intent": str(data.get("intent", "chat")).lower(), "items": moves,
            "reply": str(data.get("reply") or "").strip()}


def combine(p: Parsed, llm: Optional[Dict[str, Any]], n_bins: int,
            last_bin: Optional[int] = None) -> Dict[str, Any]:
    """Join both readers. Returns intent, items, reply, and a problem text if any.

    A bin from the LLM is only used when the sentence points at a bin, or when it is
    the bin of the last move ("now the blue pill"). Otherwise the robot asks."""
    out: Dict[str, Any] = {"intent": "chat", "items": [], "reply": "", "problem": ""}
    if p.stop:
        return {**out, "intent": "stop"}
    if p.cancel:
        return {**out, "intent": "cancel"}
    bad = [b for b in p.bins if not 1 <= b <= n_bins]
    if bad:
        return {**out, "intent": "say",
                "problem": f"There are only {n_bins} bins. Please choose bin 1 to {n_bins}."}
    if p.explain and not p.items:
        return {**out, "intent": "explain"}
    if p.describe and not p.items:
        return {**out, "intent": "describe"}

    if llm is None:
        if p.items:
            return {**out, "intent": "move", "items": p.items}
        return out

    if llm["intent"] in ("stop", "cancel", "describe") and not p.items:
        return {**out, "intent": llm["intent"]}
    l_items: List[Item] = [i for i in llm["items"] if i.bin is None or 1 <= i.bin <= n_bins]
    if not p.bin_hint:
        for li in l_items:
            if li.bin != last_bin:
                li.bin = None              # the LLM guessed a bin nobody said -> ask instead
    if llm["intent"] != "move" or not l_items:
        if p.items:
            return {**out, "intent": "move", "items": p.items}
        return {**out, "reply": llm["reply"]}
    if not p.items:
        return {**out, "intent": "move", "items": l_items}

    # Both readers found a move -> they must agree.
    r_colors = {i.color for i in p.items if i.color}
    l_colors = {i.color for i in l_items if i.color}
    if r_colors and l_colors and r_colors != l_colors:
        return {**out, "intent": "say",
                "problem": "I am not sure which pill you mean. Please say it again."}
    r_said_bins = {i.bin for i in p.items if i.bin is not None}
    l_said_bins = {i.bin for i in l_items if i.bin is not None}
    bin_clash = bool(r_said_bins and l_said_bins and not r_colors and r_said_bins != l_said_bins)
    for li in l_items:
        for ri in p.items:
            if ri.color and ri.color == li.color and None not in (ri.bin, li.bin) and ri.bin != li.bin:
                bin_clash = True
    if bin_clash:
        return {**out, "intent": "say",
                "problem": "I am not sure which bin you mean. Please say it again."}
    if not r_colors and not any(i.all for i in p.items):
        # The rule reader only caught "move something". The LLM knows more
        # (a colour word without a rule, or "tidy up" = everything).
        for li in l_items:
            if li.bin is None and len(r_said_bins) == 1:
                li.bin = next(iter(r_said_bins))
        return {**out, "intent": "move", "items": l_items}
    # The rule reader is exact about what was literally said, so it wins on details.
    # Gaps (e.g. "the same bin") are filled from the LLM.
    for ri in p.items:
        if ri.bin is None:
            for li in l_items:
                if li.bin is not None and (li.color == ri.color or len(l_items) == 1):
                    ri.bin = li.bin
                    break
    return {**out, "intent": "move", "items": p.items}
