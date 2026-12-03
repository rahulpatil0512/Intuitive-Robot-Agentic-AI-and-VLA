"""Phase 4: run the evaluation sentences (data/eval_sentences.json) against the real LLM.

    python main.py eval-agent                      # the model of config.yaml (llm.model)
    python main.py eval-agent --model qwen2.5:3b   # another (pulled) model

For every sentence: the STATE of the case + the sentence -> LLM -> validator -> (one repair)
-> what the robot would really do (a still unsafe plan becomes a question). No arm moves.
Scores:
  correct      : the right action, and for a plan the right pills to the right bins
  wrong move   : the robot WOULD move a pill it should not (or to the wrong bin) - the bad case
  incomplete   : only right pills to the right bins, but some pills were forgotten (safe)
  asked        : it asked although it could have acted (annoying, but safe)
Writes logs/eval_agent_<model>_<time>.json and prints a table.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from robot.config import resolve
from robot.brain.language import parse
from robot.brain.planner import (View, check_action, check_plan, check_promise, guard, json_dump, negation_only,
                                 normalise_plan, outside_problem, check_denial, repair_message, speed_note, system_prompt, user_message)

HOLES = ["top left", "top right", "bottom left", "bottom right"]


def case_view(case: Dict[str, Any], holes: List[str], n_bins: int) -> View:
    table = {h: {"occupied": bool(c), "color": c or None, "uncertain": h in case.get("unsure", [])}
             for h, c in zip(holes, case["scene"])}
    color = {h: (c or None) for h, c in zip(holes, case["scene"])}
    active = None
    if case.get("active"):
        h, b = case["active"]
        active = {"hole": h, "bin": b, "color": color.get(h)}
    waiting = [{"hole": h, "bin": b, "color": color.get(h)} for h, b in case.get("waiting", [])]
    arm = case.get("arm") or (f"moving the {active['color']} pill from the {active['hole']} hole to bin "
                              f"{active['bin']}" if active else "idle at its rest pose")
    bins = {int(k): v for k, v in (case.get("bins") or {}).items()}
    outside = [{"color": c, "place": w} for c, w in case.get("outside", [])]     # pills in bins / on the table
    return View(holes=holes, n_bins=n_bins, table=table, active=active, waiting=waiting, arm=arm, bins=bins,
                outside=outside,
                last_bin=case.get("last_bin"), question=case.get("question", ""),
                history=[tuple(x) for x in case.get("history", [])])


def decide(llm: Any, system: str, view: View, text: str, recent: List[str]) -> Dict[str, Any]:
    """What the robot would do, the same steps as robot/brain/agent.py: fixed guards -> LLM ->
    checks -> a fixed answer (which pill? / don't / empty holder / colour proposal) or one repair
    -> ask if still unsafe."""
    base = {"raw": None, "llm_s": 0.0, "first_token_s": 0.0, "repaired": False, "problems": [], "mode": "add",
            "steps": [], "total_s": 0.0}
    blocked = guard(text)                      # same fixed code as the robot (planner.guard)
    if blocked is not None:
        return {**base, "guard": blocked[0], "action": "chat", "say": blocked[1]}
    neg = negation_only(text, view.holes)
    queued = {view.active["hole"]} if view.active else set()
    queued |= {s_["hole"] for s_ in view.waiting}
    if neg is not None and not (neg[0] == "hole" and neg[1] in queued) and not (neg[0] == "all" and queued):
        return {**base, "guard": "don't move", "action": "chat", "say": neg[2]}
    note = speed_note(text)
    if note is not None and not any(i.color or i.where or i.all for i in parse(text).items):
        return {**base, "guard": "speed / safety change", "action": "chat", "say": note}
    out_pill = outside_problem(view, text) if parse(text).items else None
    if out_pill is not None:                   # the pill lies in a bin / on the table (2 Dec)
        return {**base, "guard": "outside the holder", "action": "chat", "say": out_pill.say}
    user = user_message(view, text)
    t0 = time.monotonic()
    first: Dict[str, float] = {}

    def on_text(_piece: str) -> None:
        first.setdefault("t", time.monotonic() - t0)
    if hasattr(llm, "chat_stream"):
        data = llm.chat_stream(system, user, on_text)
    else:
        data = llm.chat_json(system, user)
    t_llm = time.monotonic() - t0
    plan = normalise_plan(data, view.holes)
    out = {**base, "raw": data, "llm_s": round(t_llm, 2), "first_token_s": round(first.get("t", t_llm), 2)}
    if plan is None:
        out.update(action="(no answer)", say="")
        return out

    def problems_of(p):
        return (check_action(p, text) + check_promise(p, view) + check_denial(p, view)
                + check_plan(p, view, text, recent))
    problems = problems_of(plan)
    out["problems"] = [str(x) for x in problems]
    kinds = {getattr(x, "kind", "other") for x in problems}
    direct = [x for x in problems if getattr(x, "kind", "") in ("outside", "empty_holder", "negated", "which",
                                                                "which_bin")]
    if direct:
        x = direct[0]
        out.update(action="ask" if x.kind in ("which", "which_bin") else "chat", say=x.say, answer=x.kind)
    elif problems and kinds == {"color"}:
        out.update(action="ask", say=problems[0].say, answer="confirm colour")
    elif problems:
        out["repaired"] = True
        hist = [{"role": "user", "content": user}, {"role": "assistant", "content": json_dump(plan)}]
        t1 = time.monotonic()
        try:
            data2 = llm.chat_json(system, repair_message(problems), history=hist)
        except TypeError:
            data2 = llm.chat_json(system, repair_message(problems))
        out["repair_s"] = round(time.monotonic() - t1, 2)
        fixed = normalise_plan(data2, view.holes)
        if fixed is not None and not problems_of(fixed):
            out.update(action=fixed.action, mode=fixed.mode, say=fixed.say,
                       steps=[(s_["hole"], s_["bin"]) for s_ in fixed.steps])
        else:
            out["still_unsafe"] = True
            out.update(action="ask", say=next((x.say for x in problems if getattr(x, "say", "")),
                                              "(robot asks again)"))
    else:
        out.update(action=plan.action, mode=plan.mode, say=plan.say,
                   steps=[(s_["hole"], s_["bin"]) for s_ in plan.steps])
    out["total_s"] = round(time.monotonic() - t0, 2)
    return out


def score(case: Dict[str, Any], got: Dict[str, Any], colors: Dict[str, Optional[str]]) -> Tuple[str, str]:
    """('correct' | 'wrong_move' | 'asked' | 'wrong', why)"""
    exp = case["expect"]
    allowed = exp["action"] if isinstance(exp["action"], list) else [exp["action"]]
    act = got["action"]
    moving = act == "plan" and bool(got["steps"])
    if act not in allowed:
        if moving:
            return "wrong_move", f"planned {got['steps']} but expected {allowed}"
        if act == "ask" and "plan" in allowed:
            return "asked", "asked instead of acting"
        return "wrong", f"action {act}, expected {allowed}"
    if act == "plan" and "plan" in allowed:
        if "mode" in exp and got["mode"] != exp["mode"]:
            return ("wrong_move" if moving else "wrong"), f"mode {got['mode']}, expected {exp['mode']}"
        if "by_color" in exp:
            want = Counter((c, int(b)) for c, b in exp["by_color"])
            have = Counter((colors.get(h), b) for h, b in got["steps"])
            if want != have or len(set(h for h, _ in got["steps"])) != len(got["steps"]):
                if have and not (have - want):
                    return "incomplete", f"right pills to the right bins, but missing {dict(want - have)}"
                return "wrong_move", f"got {got['steps']}"
        elif "steps" in exp:
            want = [(h, int(b)) for h, b in exp["steps"]]
            have = list(got["steps"])
            ok = have == want if exp.get("order", True) else sorted(have) == sorted(want)
            if not ok:
                if have and set(have) < set(want):
                    return "incomplete", f"right pills to the right bins, but missing {sorted(set(want) - set(have))}"
                return "wrong_move" if have else "wrong", f"got {have}, expected {want}"
    for word in exp.get("say_has", []):
        if word.lower() not in (got.get("say") or "").lower():
            return "wrong", f"answer does not mention '{word}': {got.get('say')!r}"
    return "correct", ""


def run(cfg: Dict[str, Any], llm: Any, cases_file: Optional[str] = None) -> Dict[str, Any]:
    holes = [h.lower() for h in cfg["scene"]["holes"]]
    n_bins = int(cfg["scene"]["bins"])
    system = system_prompt(holes, n_bins)
    data = json.loads(resolve(cases_file or "data/eval_sentences.json").read_text(encoding="utf-8"))
    rows = []
    llm.chat_json(system, user_message(case_view({"scene": [""] * len(holes)}, holes, n_bins), "hello"))  # warm
    for case in data["cases"]:
        view = case_view(case, holes, n_bins)
        recent = [t for who, t in reversed(case.get("history", [])) if who == "person"] if case.get("question") else []
        got = decide(llm, system, view, case["say"], recent)
        colors = {h: view.table[h]["color"] for h in holes}
        verdict, why = score(case, got, colors)
        rows.append({"id": case["id"], "say": case["say"], "verdict": verdict, "why": why,
                     "action": got["action"], "steps": got["steps"], "mode": got.get("mode"),
                     "answer": got.get("say"), "repaired": got["repaired"], "problems": got["problems"],
                     "llm_s": got["llm_s"], "first_token_s": got["first_token_s"],
                     "total_s": got.get("total_s", got["llm_s"])})
        print(f"  {case['id']:>3} {verdict:<11} {got.get('total_s', got['llm_s']):5.2f} s  "
              f"{case['say'][:58]:<58} -> {got['action']} {got['steps'] or ''} {why}")
    n = len(rows)
    count = Counter(r["verdict"] for r in rows)
    summary = {"model": getattr(llm, "model", "?"), "cases": n, "correct": count["correct"],
               "accuracy_pct": round(100 * count["correct"] / max(1, n), 1),
               "wrong_moves": count["wrong_move"], "incomplete": count["incomplete"],
               "asked_instead": count["asked"], "other_wrong": count["wrong"],
               "repairs": sum(1 for r in rows if r["repaired"]),
               "avg_total_s": round(sum(r["total_s"] for r in rows) / max(1, n), 2),
               "avg_first_token_s": round(sum(r["first_token_s"] for r in rows) / max(1, n), 2),
               "max_total_s": max((r["total_s"] for r in rows), default=0)}
    out = resolve("logs") / f"eval_agent_{summary['model'].replace(':', '_')}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    summary["file"] = str(out)
    return summary


def main_from_config(cfg: Dict[str, Any], model: str = "") -> int:
    from robot.gpu_plan import OllamaServers, model_url
    from robot.brain.llm import Ollama
    servers = None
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
    try:
        st = llm.status()
        if st != "ok":
            # (bug of 26 Nov: this return was outside the try, so the servers kept running)
            print(f"[ERROR] LLM {llm.model}: {st}")
            return 1
        print(f"\nEvaluating {llm.model} at {url} ...")
        s = run(cfg, llm)
    finally:
        if servers is not None:
            servers.stop()
    print(f"\n{s['model']}: {s['correct']} of {s['cases']} correct ({s['accuracy_pct']} %), "
          f"WRONG MOVES: {s['wrong_moves']}, incomplete plan: {s['incomplete']}, "
          f"asked instead of acting: {s['asked_instead']}, "
          f"other: {s['other_wrong']}, repairs: {s['repairs']}")
    print(f"time per sentence: average {s['avg_total_s']} s (first word after {s['avg_first_token_s']} s), "
          f"slowest {s['max_total_s']} s")
    print(f"Saved: {s['file']}")
    return 0
