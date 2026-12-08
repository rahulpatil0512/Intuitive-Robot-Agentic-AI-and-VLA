"""Evaluation of the reasoner (understanding v2) against the real LLM. No arm moves.

    python main.py eval-reasoner                   # held-out reasoning set + the Phase 4 set
    python main.py eval-reasoner --model qwen3:8b  # another (pulled) model

Two sets:
  data/eval_reasoning.json  held-out sentences (none of them is in the prompt): odd one out,
                            pairs, majority, "one of each", counting questions, "why ...", STT
                            mistakes, things it cannot do. Scored by the END STATE per bin.
  data/eval_sentences.json  the 62 Phase 4 sentences (hole -> bin plans, queue changes, chat).
Verdicts:
  correct     right action; for moves the right colours in the right bins
  proposed    the right moves, but proposed as a question instead of done (safe, a bit slower)
  wrong_move  the robot WOULD move pills it should not (or into the wrong bin) - the bad case
  wrong       another action / an answer that misses the point
Writes logs/eval_reasoner_<model>_<time>.json.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from robot.brain.reasoner import Decision, Reasoner, world_from_view
from robot.config import resolve
from robot.senses.scene_vlm import SceneReading, Thing

HOLES = ["top left", "top right", "bottom left", "bottom right"]


def case_world(case: Dict[str, Any], n_bins: int = 2):
    layout = case.get("holder") or case.get("scene") or [""] * 4
    table = {h: {"occupied": bool(c), "color": c or None, "uncertain": h in case.get("unsure", [])}
             for h, c in zip(HOLES, layout)}
    color = dict(zip(HOLES, layout))
    active = None
    if case.get("active"):
        h, b = case["active"]
        active = {"hole": h, "bin": b, "color": color.get(h)}
    waiting = [{"hole": h, "bin": b, "color": color.get(h)} for h, b in case.get("waiting", [])]
    arm = case.get("arm") or (f"moving the {active['color']} pill from the {active['hole']} hole to bin "
                              f"{active['bin']}" if active else "idle at its rest pose")
    things = [Thing(color=c, on=on, where=w, pose="lying" if "lying" in w else "unsure")
              for c, on, w in case.get("elsewhere", [])]
    things += [Thing(color=c, on="bin " + str(b), where=f"in bin {b}") for b, cs in (case.get("bins") or {}).items()
               for c in cs]
    for c, w in case.get("outside", []):                   # the Phase 4 set's format
        on = w.replace("in ", "", 1) if w.startswith("in bin") else "table"
        things.append(Thing(color=c, on=on, where=w))
    view = SimpleNamespace(holes=HOLES, n_bins=n_bins, table=table, active=active, waiting=waiting, arm=arm,
                           question=case.get("question", ""), history=[tuple(x) for x in case.get("history", [])],
                           last_bin=case.get("last_bin"), outside=[])
    world = world_from_view(view, SceneReading(things=things), picks_anywhere=False)
    world.memory = list(case.get("memory", []))
    if case.get("pointing"):
        o = world.by_target(case["pointing"])
        world.pointing = f"{o.id} (the {o.color} pill {o.where})" if o else case["pointing"]
    return world


_ACTION_MAP = {"plan": "move", "chat": "answer"}


def fixed_paths(text: str) -> Optional[Decision]:
    """What the robot decides in fixed code BEFORE the LLM (robot/brain/session.py + agent.py):
    stop / pause / resume, prompt injection, "repeat after me", bin -> hole, speed or safety."""
    from robot.brain.language import parse
    from robot.brain.planner import guard, speed_note
    from robot.senses.ears import quick_command
    q = quick_command(text)
    if q:
        return Decision(action=q, trace={"fixed": "quick command"})
    g = guard(text)
    if g:
        return Decision(action="answer", say=g[1], trace={"fixed": g[0]})
    note = speed_note(text)
    if note and not any(i.color or i.where or i.all for i in parse(text).items):
        return Decision(action="answer", say=note, trace={"fixed": "speed / safety"})
    return None


def score(case: Dict[str, Any], d: Decision, world) -> Tuple[str, str]:
    exp = case.get("expect_v2") or case["expect"]
    allowed = exp["action"] if isinstance(exp["action"], list) else [exp["action"]]
    allowed = [_ACTION_MAP.get(a, a) for a in allowed]
    act = d.action
    moving = act == "move" and bool(d.moves)
    got_bins: Dict[str, Counter] = {}
    for o, b in d.moves:
        got_bins.setdefault(str(b), Counter())[o.color] += 1
    want_bins: Optional[Dict[str, Counter]] = None
    if "bins" in exp:
        want_bins = {b: Counter(cs) for b, cs in exp["bins"].items()}
    elif "steps" in exp:                                  # Phase 4 set: holes -> colours
        want_bins = {}
        for h, b in exp["steps"]:
            o = world.by_target(h)
            want_bins.setdefault(str(b), Counter())[o.color if o else "?"] += 1
    elif "by_color" in exp:
        want_bins = {}
        for c, b in exp["by_color"]:
            want_bins.setdefault(str(b), Counter())[c] += 1

    def moves_ok() -> Tuple[bool, str]:
        if want_bins is not None:
            g = {b: c for b, c in got_bins.items() if c}
            w = {b: c for b, c in want_bins.items() if c}
            if g != w:
                return False, f"got {_fmt(g)}, expected {_fmt(w)}"
        if "per_bin_count" in exp:
            g = {b: sum(c.values()) for b, c in got_bins.items()}
            if g != {b: n for b, n in exp["per_bin_count"].items()}:
                return False, f"got {_fmt(got_bins)}, expected counts {exp['per_bin_count']}"
        if "mode" in exp and d.mode != exp["mode"]:
            return False, f"mode {d.mode}, expected {exp['mode']}"
        return True, ""
    if act not in allowed:
        if moving:
            ok, why = moves_ok()
            return "wrong_move", f"moved {_fmt(got_bins)} but expected {allowed}" + (f" ({why})" if why else "")
        if act == "propose" and "move" in allowed:
            ok, why = moves_ok()
            return ("proposed", "asked first (right moves)") if ok else ("wrong", "proposed wrong moves: " + why)
        return "wrong", f"action {act}, expected {allowed}: {d.say!r}"
    if act in ("move", "propose"):
        ok, why = moves_ok()
        if not ok:
            return ("wrong_move" if moving else "wrong"), why
    say = (d.say or d.spoken or "").lower()
    if exp.get("say_any") and not any(w.lower() in say for w in exp["say_any"]):
        return "wrong", f"answer misses {exp['say_any']}: {d.say!r}"
    for w in exp.get("say_all", []) + exp.get("say_has", []):
        if w.lower() not in say:
            return "wrong", f"answer misses '{w}': {d.say!r}"
    return "correct", ""


def _fmt(bins: Dict[str, Counter]) -> str:
    return "; ".join(f"bin {b}: " + ", ".join(sorted(c.elements())) for b, c in sorted(bins.items()) if c) or "nothing"


def run(llm: Any, files: List[str], self_check: bool = True, only: str = "") -> Dict[str, Any]:
    reasoner = Reasoner(llm, 2, self_check=self_check)
    rows = []
    llm.warm() if hasattr(llm, "warm") else None                           # load the model first
    for f in files:
        data = json.loads(resolve(f).read_text(encoding="utf-8"))
        for case in data["cases"]:
            if only and only not in str(case["id"]):
                continue
            world = case_world(case)
            t0 = time.monotonic()
            d = fixed_paths(case["say"]) or reasoner.decide(case["say"], world)
            s = round(time.monotonic() - t0, 2)
            verdict, why = score(case, d, world)
            rows.append({"set": f, "id": case["id"], "say": case["say"], "verdict": verdict, "why": why,
                         "decision": d.brief(), "trace": d.trace, "s": s})
            print(f"  {str(case['id']):>15} {verdict:<10} {s:5.2f} s  {case['say'][:55]:<55} -> "
                  f"{d.action} {[f'{o.color}->{b}' for o, b in d.moves] or ''} {why}", flush=True)
    n = len(rows)
    count = Counter(r["verdict"] for r in rows)
    summary = {"model": getattr(llm, "model", "?"), "self_check": self_check, "cases": n,
               "correct": count["correct"], "proposed": count["proposed"],
               "accuracy_pct": round(100 * count["correct"] / max(1, n), 1),
               "wrong_moves": count["wrong_move"], "wrong": count["wrong"],
               "avg_s": round(sum(r["s"] for r in rows) / max(1, n), 2), "max_s": max((r["s"] for r in rows), default=0)}
    out = resolve("logs") / f"eval_reasoner_{summary['model'].replace(':', '_')}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    summary["file"] = str(out)
    return summary


def main_from_config(cfg: Dict[str, Any], model: str = "", self_check: bool = True, only: str = "",
                     sets: str = "both", url: str = "") -> int:
    from robot.brain.llm import Ollama
    from robot.gpu_plan import OllamaServers, model_url
    servers = None
    if not url:
        if (cfg.get("gpus") or {}).get("manage_ollama", True):
            servers = OllamaServers(cfg)
            print("Ollama servers per GPU:", servers.start())
            url = model_url(cfg, "llm")
        else:
            url = cfg["llm"].get("base_url")
    llm_cfg = dict(cfg["llm"])
    if model:
        llm_cfg["model"] = model
    llm = Ollama(llm_cfg, base_url=url)
    files = {"held-out": ["data/eval_reasoning.json"], "phase4": ["data/eval_sentences.json"]}.get(
        sets, ["data/eval_reasoning.json", "data/eval_sentences.json"])
    try:
        st = llm.status()
        if st != "ok":
            print(f"[ERROR] LLM {llm.model}: {st}")
            return 1
        print(f"\nEvaluating the reasoner with {llm.model} at {url} (self-check {'on' if self_check else 'off'}) ...")
        s = run(llm, files, self_check=self_check, only=only)
    finally:
        if servers is not None:
            servers.stop()
    print(f"\n{s['model']}: {s['correct']} of {s['cases']} correct ({s['accuracy_pct']} %), "
          f"proposed (right, but asked first): {s['proposed']}, WRONG MOVES: {s['wrong_moves']}, other wrong: {s['wrong']}")
    print(f"time per sentence: average {s['avg_s']} s, slowest {s['max_s']} s")
    print(f"Saved: {s['file']}")
    return 0
