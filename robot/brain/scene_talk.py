"""Questions about the table, answered from what the robot SEES (fixed code, no LLM).

7 Dec robot test: the 7B LLM answered "How many red pills are there?" with a wrong count and a
question back, "Is there any red pill in the pill holder?" with "Is there a red pill in the bottom
right hole?", and a correction ("No, there are 3 blue pills") with a plan. These are facts about
the scene; the robot answers them from its scene reading (OpenCV + VLM check).

Also here: where a sentence says a pill IS ("the blue pill near bin 1", "the red one on the table",
"the one on top of the holder") - so a move request never takes a pill from somewhere else.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from robot.brain.language import BASIC_COLORS, _SYNONYMS, canon_color

_COLOR_ALT = "|".join(sorted(BASIC_COLORS + list(_SYNONYMS), key=len, reverse=True))
_NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())).strip()


# ---------------------------------------------------------------- places ---
def place_said(text: str) -> Optional[str]:
    """The place a sentence gives for a pill (not the destination bin):
    'holder top' | 'table' | 'floor' | 'bin 1' | 'near bin 1' | 'holder' | 'lying' | None."""
    t = norm(text)
    # cut off the destination: "... to / into / in bin 2" at the END is where it goes, not where it is
    t = re.sub(r"\b(?:to|into|in|inside|onto)\s+(?:the\s+)?(?:bin|box)\s*(?:number\s*)?(?:\d|one|two|three)\s*(?:please)?$",
               " ", t).strip()
    if re.search(r"\b(?:on top of|top of|on|lying on)\s+(?:the\s+)?(?:pill\s+)?holder\b", t):
        return "holder top"
    m = re.search(r"\b(?:near|next to|beside|close to|by|around|in front of|behind)\s+(?:the\s+)?(?:bin|box)\s*(\d|one|two)\b", t)
    if m:
        return f"near bin {({'one': '1', 'two': '2'}).get(m.group(1), m.group(1))}"
    if re.search(r"\b(?:on|from|off)\s+the\s+(?:floor|ground)\b", t):
        return "floor"
    if re.search(r"\b(?:on|from|off)\s+the\s+(?:table|board|desk)\b|\bon the table\b|\blying\b|\bloose\b", t):
        return "table"
    # a bin is where the pill IS only with "from / out of bin 1" or "the pill in bin 1 ... to bin 2";
    # "put 2 in bin 1 and one in bin 2" names destinations
    m = re.search(r"\b(?:from|out of)\s+(?:the\s+)?(?:bin|box)\s*(\d|one|two)\b", t) or \
        re.search(r"\b(?:pill|one|capsule)\s+(?:that s\s+|which is\s+|lying\s+)?(?:in|inside)\s+(?:the\s+)?(?:bin|box)\s*"
                  r"(\d|one|two)\b(?=.*\b(?:to|into)\s+(?:the\s+)?(?:bin|box|other))", t)
    if m:
        return f"bin {({'one': '1', 'two': '2'}).get(m.group(1), m.group(1))}"
    if re.search(r"\b(?:in|from)\s+(?:the\s+)?(?:pill\s+)?holder\b|\bhole\b", t):
        return "holder"
    return None


def matches_place(thing: Any, place: str) -> bool:
    on, where = getattr(thing, "on", ""), getattr(thing, "where", "")
    if place == "holder":
        return on == "hole"
    if place == "holder top":
        return on == "holder top"
    if place.startswith("near bin"):
        return on in ("table", "bin edge", "floor", "holder top") and place[5:] in where
    if place.startswith("bin"):
        return on == place
    if place == "table":
        return on in ("table", "holder top", "bin edge")
    if place == "floor":
        return on == "floor"
    return False


def colours_said(text: str) -> List[str]:
    out = []
    for w in re.findall(rf"\b({_COLOR_ALT})\b", norm(text)):
        c = canon_color(w)
        if c and c not in out:
            out.append(c)
    return out


# ------------------------------------------------------------- questions ---
_HOW_MANY = re.compile(r"\bhow many\b")
_IS_THERE = re.compile(r"^(?:and |so |okay |ok |now )?(?:is there|are there|do you see|can you see|do you have|"
                       r"is any|are any)\b")
_WHERE = re.compile(r"^(?:and |so |okay |ok |now )?where (?:is|are|s)\b|\bwhere (?:they|it) (?:are|is)\b")
_IN_PLACE = re.compile(r"\bwhat (?:is|s|do you see|can you see|have you got) (?:in|on) (?:the )?(holder|pill holder|bin \d|bins|table)\b")
# a statement about what is ON THE TABLE ("No, there are 3 blue pills", "you missed one", "look again"),
# not a correction of a command ("No, not that pill, the other one")
_CORRECTION = re.compile(r"\b(?:look again|check again|count again|look properly|you missed|you didn t see|"
                         r"there are (?:total |in total |actually )?(?:\d|one|two|three|four|five|six|seven|eight)|"
                         r"there is (?:another|one more|also)|there are more|i see (?:\d|two|three|four|five|six))\b")
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}


def is_scene_question(text: str) -> bool:
    t = norm(text)
    if re.search(r"\b(?:put|move|place|take|pick|sort|drop|grab|bring)\b", t) and not t.startswith(("is there", "are there", "how many")):
        return False
    return bool(_HOW_MANY.search(t) or _IS_THERE.search(t) or _WHERE.search(t) or _IN_PLACE.search(t))


def is_correction(text: str) -> Optional[Tuple[Optional[str], Optional[int]]]:
    """'No, there are total 3 blue pills.' -> ('blue', 3); 'you missed one' -> (None, None); else None."""
    t = norm(text)
    if re.search(r"\b(?:put|move|place|take|pick|sort|drop|grab)\b", t):
        return None
    if not _CORRECTION.search(t) or not re.search(r"\b(?:pill|pills|there|missed|again|wrong|more|see)\b", t):
        return None
    m = re.search(rf"\b(\d|{'|'.join(_WORDNUM)})\s+(?:({_COLOR_ALT})\s+)?(?:pill|pills|ones|capsules)\b", t)
    n = None
    color = None
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else _WORDNUM[m.group(1)]
        color = canon_color(m.group(2)) if m.group(2) else None
    if color is None:
        cs = colours_said(t)
        color = cs[0] if cs else None
    return color, n


def _count_words(things: List[Any]) -> str:
    by: Dict[str, int] = {}
    for t in things:
        by[t.color] = by.get(t.color, 0) + 1
    return _join([f"{'a' if n == 1 else _NUM.get(n, n)} {c} pill{'s' if n > 1 else ''}" for c, n in by.items()])


def _join(parts: List[str]) -> str:
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _where_list(things: List[Any]) -> str:
    """'in the top left and bottom right holes, and one on the table near bin 2'"""
    holes = [t.hole for t in things if t.on == "hole" and t.hole]
    parts = []
    if holes:
        parts.append(f"in the {holes[0]} hole" if len(holes) == 1 else
                     f"in the {_join(holes)} holes")
    by: Dict[str, int] = {}
    for t in things:
        if t.on == "hole" and t.hole:
            continue
        w = t.where if t.on != "hole" else "in the holder"
        by[w] = by.get(w, 0) + 1
    rest = [(f"{_NUM.get(n, n)} " if n > 1 else ("one " if holes else "")) + w for w, n in by.items()]
    return _join(parts + rest)


def _filter(things: List[Any], text: str) -> Tuple[List[Any], List[str], Optional[str]]:
    cs = colours_said(text)
    place = place_said(text)
    out = [t for t in things if (not cs or t.color in cs)]
    if place:
        out = [t for t in out if matches_place(t, place)]
    return out, cs, place


def _place_words(place: Optional[str], lead: str = " ") -> str:
    """' in the holder', ' near bin 1', ... ('' for no place). lead='' gives it without the space."""
    words = {None: "", "holder": "in the holder", "holder top": "on top of the holder",
             "table": "outside the holder", "floor": "on the floor"}.get(
        place, place if place and place.startswith("near") else (f"in {place}" if place else ""))
    return (lead + words) if words else ""


def answer_question(text: str, reading: Any) -> Optional[str]:
    """The answer to a question about the table, or None (not such a question)."""
    if reading is None or not is_scene_question(text):
        return None
    t = norm(text)
    things = list(getattr(reading, "things", []))
    sel, cs, place = _filter(things, text)
    what = f"{_join(cs)} " if cs else ""
    pw = _place_words(place)
    if _HOW_MANY.search(t):
        n = len(sel)
        if n == 0:
            return f"I don't see any {what}pills{pw}."
        detail = _where_list(sel) if len({x.where for x in sel}) > 1 or not place else ""
        head = f"{_NUM.get(n, n).capitalize()} {what}pill{'s' if n != 1 else ''}{pw}"
        if len(cs) != 1 and len({x.color for x in sel}) > 1:
            head += f": {_count_words(sel)}"
        return head + (f" - {detail}." if detail and len(sel) > 1 else
                       (f", {sel[0].where if sel[0].on != 'hole' else 'in the ' + sel[0].hole + ' hole'}." if n == 1 else "."))
    if _WHERE.search(t) or _IS_THERE.search(t):
        if not sel:
            others = [x for x in things if (not cs or x.color in cs)]
            if place and others:
                return f"No, not{pw}. I see {_count_words(others)}: {_where_list(others)}."
            return f"No, I don't see any {what}pill{pw}."
        if len(sel) == 1:
            x = sel[0]
            where = f"in the {x.hole} hole" if x.on == "hole" else x.where
            return f"Yes, one: the {x.color} pill {where}." if _IS_THERE.search(t) else f"The {x.color} pill is {where}."
        if _IS_THERE.search(t):
            return f"Yes, {_NUM.get(len(sel), len(sel))}: {_where_list(sel)}."
        return f"I see {_count_words(sel)}: {_where_list(sel)}."
    m = _IN_PLACE.search(t)
    if m:
        p = m.group(1)
        if "holder" in p:
            sel = [x for x in things if x.on == "hole"]
            top = [x for x in things if x.on == "holder top"]
            out = (f"In the holder: {_count_words(sel)}." if sel else "The holder's holes are empty.")
            if top:
                out += f" And {_count_words(top)} lying on top of it."
            return out
        if p.startswith("bin "):
            sel = [x for x in things if x.on == p]
            return f"In {p}: {_count_words(sel)}." if sel else f"{p.capitalize()} is empty."
        if p == "bins":
            parts = []
            for b in ("bin 1", "bin 2"):
                s = [x for x in things if x.on == b]
                parts.append(f"{b}: {_count_words(s) if s else 'empty'}")
            return "; ".join(parts).capitalize() + "."
        sel = [x for x in things if x.on in ("table", "holder top", "bin edge", "floor")]
        return f"Outside the holder and the bins: {_count_words(sel)} - {_where_list(sel)}." if sel \
            else "Nothing lies on the table outside the holder and the bins."
    return None


def answer_correction(color: Optional[str], n: Optional[int], reading: Any, place: Optional[str] = None) -> str:
    """After a fresh look: agree, or say honestly what it sees and ask where the rest is.
    place: where the person said they are ("there are 2 blue pills in the holder")."""
    things = [x for x in getattr(reading, "things", []) if (color is None or x.color == color)
              and (place is None or matches_place(x, place))]
    what = f"{color} " if color else ""
    have = len(things)
    if n is not None and have >= n:
        return (f"You're right, I looked again: {_NUM.get(have, have)} {what}pill{'s' if have != 1 else ''} - "
                f"{_where_list(things)}.")
    if n is not None:
        seen = f"{_NUM.get(have, have)}: {_where_list(things)}" if things else "none"
        return (f"I looked again and still see only {seen}. Where is the "
                f"{'other one' if n - have == 1 else 'rest'}? If it is under the arm or in a dark corner, "
                "I can miss it.")
    if things:
        return f"I looked again. I see {_count_words(things)}: {_where_list(things)}."
    return f"I looked again, but I don't see any {what}pill."
