"""The hands (Phase 4): the task executor. It owns the task queue and the arm.

One thread takes the next step from the queue and runs it with the persistent robot
runtime (no reload between pills): announce -> move -> look again -> report.
Everybody else only talks to the queue, from any thread, and never waits for the arm:

  add(steps)       new steps at the end ("after this, the blue one")
  replace(steps)   the waiting steps become this list ("use bin 1 instead", "skip the blue one")
  cancel()         drop every waiting step; a step not yet started (arm still at rest) stops too
  pause()/resume() wait after the current pill / go on. If the arm has not left its rest pose
                   yet, it stops at once and the step waits at the front of the queue.
  stop_now()       EMERGENCY STOP: the arm holds where it is, the queue is emptied
  go_home()        slow trip back to the rest pose (after an emergency stop)

Before each step the live scene is checked again: if the pill is gone (or another colour)
since it was planned, the step is skipped and the robot says why.
"""
from __future__ import annotations

import itertools
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from robot.senses.mouth import say_safety
from robot.senses.perception import _join

from robot.body.target import parse_spot
from robot.senses.perception import Hole

log = logging.getLogger(__name__)

PALE = ("white", "grey")


def still_holds(hole: Hole, color: Optional[str], in_bin: Optional[bool]) -> bool:
    """After a pick: does the hole still hold THE pill that was taken (so a retry makes sense)?
    The camera reads an emptied hole with glare as a pale, unsure "pill" (8 Dec: "white").
      * the same colour (even if unsure)              -> still there
      * pale or no colour, for a coloured pill         -> an empty hole
      * another strong colour                          -> still there (the pill tilted), unless the
                                                          pill was seen arriving in the bin"""
    if not hole.occupied:
        return False
    got = hole.color or hole.cv_color
    if not color or color in PALE:
        return in_bin is not True                     # a white pill: only the bin can tell
    if got == color:
        return True                                   # the same colour (even if unsure): still there
    if got in PALE or got is None:
        return False
    return in_bin is not True


class Hands:
    def __init__(self, cfg: Dict[str, Any], eyes: Any, arm: Any, voice: Any,
                 log_event: Optional[Callable[[str, Dict[str, Any]], None]] = None) -> None:
        self.cfg, self.eyes, self.arm, self.voice = cfg, eyes, arm, voice
        self.opts = cfg.get("agent", {})
        self.retries = int(cfg["vla"].get("retries", 1))
        # a pill that was missed (after its quick retry) is tried once more after the other pills
        # of the task, instead of dropping the rest of the task (3 Dec: "it only completes half")
        self.retry_later = bool(cfg["vla"].get("retry_later", True))
        # brief: say the plan once, then only problems and "All done." (agent.talk: brief | full)
        self.brief = str(self.opts.get("talk", "brief")).lower() != "full"
        self.on_gave_up: Optional[Callable[[List[Dict[str, Any]]], None]] = None   # agent: "try again?"
        self.log_event = log_event
        self.on_step_done: Optional[Callable[[Dict[str, Any]], None]] = None
        self.pending: List[Dict[str, Any]] = []
        self.active: Optional[Dict[str, Any]] = None
        self.paused = False
        self.stopped = False                 # an emergency stop happened; cleared by go_home()
        self.stop_epoch = 0                  # +1 at every emergency stop (plans made before it are void)
        self.history: List[Dict[str, Any]] = []      # finished steps (newest last)
        self.tasks: Dict[int, Dict[str, Any]] = {}
        self._ids = itertools.count(1)
        self._task_ids = itertools.count(1)
        self._cond = threading.Condition()
        self._arm_lock = threading.Lock()
        self._quit = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # =========================================================== threads ===
    def start(self) -> "Hands":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="hands", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        self._quit.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _say(self, text: str) -> None:
        try:
            self.voice.say(text)
        except Exception:  # noqa: BLE001
            log.exception("speaking failed")

    def _log(self, kind: str, **data: Any) -> None:
        if self.log_event is not None:
            try:
                self.log_event(kind, data)
            except Exception:  # noqa: BLE001
                log.exception("log failed")

    # ============================================================ queue ====
    def add(self, steps: List[Dict[str, Any]], text: str = "", replace: bool = False) -> int:
        """Queue the steps (each {"hole", "bin", "color"}) of one task. Returns the task id."""
        tid = next(self._task_ids)
        with self._cond:
            self.interrupted = []                 # a new task: what a stop interrupted is forgotten
            queued = self.active is not None or bool(self.pending)
            items = [{**s, "id": next(self._ids), "task": tid, "n": i, "of": len(steps), "text": text,
                      "queued": queued and not replace} for i, s in enumerate(steps)]
            self.tasks[tid] = {"text": text, "steps": [i["id"] for i in items], "results": []}
            if replace:
                dropped = list(self.pending)
                self.pending = items
            else:
                dropped = []
                self.pending.extend(items)
            self._cond.notify_all()
        self._log("queue", op="replace" if replace else "add", task=tid,
                  steps=[self._brief(i) for i in items], dropped=[self._brief(i) for i in dropped])
        return tid

    def replace(self, steps: List[Dict[str, Any]], text: str = "") -> int:
        return self.add(steps, text, replace=True)

    def cancel(self, reason: str = "") -> Dict[str, Any]:
        """Drop the waiting steps. The pill being moved now is finished, unless the arm has not
        left its rest pose yet: then it stops there too (nothing is lost)."""
        with self._cond:
            dropped = list(self.pending)
            self.pending.clear()
            self.paused = False
            active = self.active
            self._cond.notify_all()
        stopping = False
        if active is not None:
            active["cancel"] = True
            stopping = self._soft_stop()
        self._log("queue", op="cancel", reason=reason, dropped=[self._brief(i) for i in dropped],
                  active=self._brief(active) if active else None)
        return {"dropped": dropped, "active": active, "soft_stop": stopping}

    def pause(self) -> Dict[str, Any]:
        with self._cond:
            self.paused = True
            active = self.active
            waiting = len(self.pending)
        if active is not None:
            self._soft_stop()
        self._log("queue", op="pause", active=self._brief(active) if active else None, waiting=waiting)
        return {"active": active, "waiting": waiting}

    def take_interrupted(self) -> List[Dict[str, Any]]:
        with self._cond:
            out, self.interrupted = list(getattr(self, "interrupted", [])), []
        return out

    def resume(self) -> int:
        with self._cond:
            was = self.paused
            self.paused = False
            self._cond.notify_all()
            n = len(self.pending)
        self._log("queue", op="resume", waiting=n, was_paused=was)
        return n

    def stop_now(self, reason: str = "stop") -> Dict[str, Any]:
        """EMERGENCY STOP from any thread: the arm holds at once, the queue is emptied."""
        t0 = time.monotonic()
        with self._cond:
            moving = self.active is not None
        arm_busy = getattr(self.arm, "busy", lambda: False)
        estop = getattr(self.arm, "estop", None)
        if estop is not None and (moving or arm_busy()):     # idle: nothing to stop, no trip home needed
            try:
                estop(reason)
            except Exception:  # noqa: BLE001
                log.exception("arm estop failed")
        with self._cond:
            dropped = list(self.pending)
            self.pending.clear()
            active = self.active
            self.stopped = active is not None or self.stopped
            self.paused = False
            self.stop_epoch += 1
            # what the stop interrupted, for "continue" after "go home" (3 Dec: "Then continue the
            # action." -> "There is nothing waiting to continue.")
            self.interrupted = [{k: v for k, v in s.items() if k in ("hole", "bin", "color")}
                                for s in ([active] if active else []) + dropped]
            self._cond.notify_all()
        self._log("estop", reason=reason, active=self._brief(active) if active else None,
                  dropped=[self._brief(i) for i in dropped], ms=round((time.monotonic() - t0) * 1000, 1))
        return {"active": active, "dropped": dropped}

    def go_home(self) -> bool:
        """Slow trip back to the rest pose (only when the arm is not doing a step)."""
        fn = getattr(self.arm, "go_home", None)
        with self._arm_lock:
            ok = True if fn is None else bool(fn())
        with self._cond:
            if ok:
                self.stopped = False
            self._cond.notify_all()
        self._log("home", ok=ok)
        return ok

    def _soft_stop(self) -> bool:
        fn = getattr(self.arm, "soft_stop", None)
        if fn is None:
            return False
        try:
            fn()
            return True
        except Exception:  # noqa: BLE001
            log.exception("soft stop failed")
            return False

    # ============================================================ status ===
    def busy(self) -> bool:
        with self._cond:
            return self.active is not None or (bool(self.pending) and not self.paused)

    def snapshot(self) -> Dict[str, Any]:
        with self._cond:
            st = {"active": dict(self.active) if self.active else None,
                  "pending": [dict(p) for p in self.pending], "paused": self.paused,
                  "stopped": self.stopped, "epoch": self.stop_epoch}
        try:
            st["arm"] = dict(self.arm.status()) if hasattr(self.arm, "status") else {}
        except Exception:  # noqa: BLE001
            st["arm"] = {}
        return st

    def wait_idle(self, timeout: float = 120.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self.active is not None or (self.pending and not self.paused and not self.stopped):
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._cond.wait(min(left, 0.2))
        return True

    def recent_done(self, seconds: float = 6.0) -> List[str]:
        """Holes emptied by the arm in the last seconds (the live view may still show them full)."""
        now = time.monotonic()
        with self._cond:
            return [h["hole"] for h in self.history if h.get("outcome") in ("done", "dropped?")
                    and now - h.get("t_end", 0) < seconds]

    @staticmethod
    def _brief(s: Optional[Dict[str, Any]]) -> Optional[str]:
        if not s:
            return None
        return f"{s.get('color') or 'pill'} {s['hole']}->bin {s['bin']}"

    # ============================================================== loop ===
    def _loop(self) -> None:
        while not self._quit.is_set():
            with self._cond:
                while not self._quit.is_set() and (not self.pending or self.paused or self.stopped):
                    self._cond.wait(0.2)
                if self._quit.is_set():
                    return
                step = self.pending.pop(0)
                step["epoch"] = self.stop_epoch
                self.active = step
                self._cond.notify_all()
            try:
                result = self._run_step(step)
            except Exception as exc:  # noqa: BLE001 - the hands thread must never die
                log.exception("step failed")
                result = {**step, "outcome": "arm_error", "note": str(exc)}
                self._say("Something went wrong with the arm. Please check it.")
                with self._cond:
                    self.pending.clear()
            with self._cond:
                self.active = None
                if result.get("outcome") not in ("requeued", "cancelled"):
                    result["t_end"] = time.monotonic()
                    self.history.append(result)
                    task = self.tasks.get(step["task"])
                    if task is not None:
                        task["results"].append(result)
                self._cond.notify_all()
            self._log("step_done", **{k: v for k, v in result.items() if k not in ("text",)})
            if self.on_step_done is not None and result.get("outcome") not in ("requeued", "cancelled"):
                try:
                    self.on_step_done(result)
                except Exception:  # noqa: BLE001
                    log.exception("on_step_done failed")
            self._maybe_all_done(step, result)

    def _maybe_all_done(self, step: Dict[str, Any], result: Dict[str, Any]) -> None:
        """The task's last step is finished: "All done.", or a short summary + "Shall I try again?"."""
        task = self.tasks.get(step["task"])
        if task is None or step["of"] <= 1:
            return
        with self._cond:
            if any(p.get("task") == step["task"] for p in self.pending):
                return                                    # more of this task is waiting (a late retry)
        last = {}
        for r in task["results"]:
            last[r.get("id")] = r                         # a late retry replaces the first result
        if len(last) < len(task["steps"]):
            return
        outs = [r.get("outcome") for r in last.values()]
        if any(o in ("estop", "cancelled", "requeued") for o in outs):
            return
        if all(o == "done" for o in outs):
            self._say("All done.")
            return
        missed = [r for r in last.values() if r.get("outcome") == "missed"]
        n_ok = sum(1 for o in outs if o in ("done", "dropped?"))
        if missed:
            self._say(f"I moved {n_ok} of {len(outs)} pills.")
            self._gave_up([{k: r[k] for k in ("hole", "bin", "color") if k in r} for r in missed])

    def _gave_up(self, steps: List[Dict[str, Any]]) -> None:
        names = " and ".join(f"the {s.get('color') or ''} pill in the {s['hole']} hole".replace("the  pill", "the pill")
                             for s in steps)
        self._say(f"{names[0].upper()}{names[1:]} is still there. Please check it stands straight in its hole. "
                  "Shall I try again?")
        if self.on_gave_up is not None:
            try:
                self.on_gave_up([{k: s[k] for k in ("hole", "bin", "color") if k in s} for s in steps])
            except Exception:  # noqa: BLE001
                log.exception("on_gave_up failed")

    # -------------------------------------------------------------- step ---
    def _still_there(self, step: Dict[str, Any]) -> Optional[str]:
        """None if the pill is still where it was planned, else a spoken reason to skip it."""
        try:
            scene = self.eyes.look(use_vlm=False)
        except Exception:  # noqa: BLE001
            return None                                   # cannot tell: trust the plan
        hole = scene.hole(step["hole"])
        if hole is None:
            return None
        what = f"the {step['color']} pill" if step.get("color") else "the pill"
        if hole.occupied and not still_holds(hole, step.get("color"), None):
            # 8 Dec: an emptied hole reads as a pale, unsure "pill" (glare). Before skipping, let the
            # VLM look at that hole once (a pale pink pill can read white to OpenCV).
            try:
                hole = self.eyes.look(use_vlm=True).hole(step["hole"]) or hole
            except Exception:  # noqa: BLE001
                pass
            if hole.occupied and not still_holds(hole, step.get("color"), None):
                hole = Hole(name=step["hole"], occupied=False)
        if not hole.occupied:
            return f"{what[0].upper() + what[1:]} in the {step['hole']} hole is not there any more. I skip it."
        if step.get("color") and hole.color and not hole.uncertain and hole.color != step["color"]:
            return (f"The pill in the {step['hole']} hole is {hole.color} now, not {step['color']}. "
                    "I skip it.")
        return None

    def _run_step(self, s: Dict[str, Any]) -> Dict[str, Any]:
        with self._cond:
            if self.paused:                            # paused while it was being taken from the queue
                self.pending.insert(0, s)
                return {**s, "outcome": "requeued"}
        why = self._still_there(s)
        if why:
            self._say(why)
            return {**s, "outcome": "skipped", "note": why}
        color = s.get("color") or "pill"
        if not self.brief:
            if s["of"] > 1:
                self._say(f"{'First' if s['n'] == 0 else 'Next'}, the {color} pill in the {s['hole']} hole.")
            elif s.get("queued"):
                self._say(f"Now the {color} pill in the {s['hole']} hole.")
        elif s.get("late_retry") and s.get("of", 1) > 1:
            self._say(f"Now the {color} one from the {s['hole']} again.")
        verify = bool(self.opts.get("verify_after_move", True))
        outcome, attempts, note = "unknown", 0, ""
        res: Dict[str, Any] = {}
        before = None
        try:
            before = self.eyes.look(use_vlm=False)
        except Exception:  # noqa: BLE001
            pass
        for attempt in range(self.retries + 1):
            attempts += 1
            with self._cond:
                void = self.stop_epoch != s.get("epoch", self.stop_epoch) or s.get("cancel")
                if not void and self.paused and attempt == 0:
                    self.pending.insert(0, {**s, "queued": True})      # paused before it started
                    return {**s, "outcome": "requeued"}
            if void:                                   # stopped or cancelled before the arm started
                return {**s, "outcome": "cancelled", "attempts": attempts - 1}
            t_start = time.monotonic()
            with self._arm_lock:
                code = self.arm.move(s.get("color"), s["hole"], s["bin"])
            moved_at = time.monotonic()
            arm_out = getattr(getattr(self.arm, "last", None), "outcome", None)
            res = {"arm_outcome": arm_out, "arm_s": round(moved_at - t_start, 2)}
            last = getattr(self.arm, "last", None)
            if last is not None and getattr(last, "first_motion_s", None) is not None:
                res["left_rest_s"] = last.first_motion_s
            if arm_out == "cancelled":
                # pause / cancel arrived before the arm left its rest pose: nothing happened
                with self._cond:
                    if s.get("cancel") or not self.paused:
                        return {**s, "outcome": "cancelled", **res}
                    self.pending.insert(0, {**s, "queued": True})
                return {**s, "outcome": "requeued", **res}
            if arm_out == "estop" or (code != 0 and arm_out in ("needs_home", "watchdog", "error")):
                outcome = "estop" if arm_out == "estop" else "arm_error"
                note = getattr(last, "note", "") if last is not None else ""
                break
            if code != 0 and arm_out not in ("stalled", "stuck", "timeout", "missed"):
                outcome = "arm_error"
                break
            if arm_out == "stalled" and attempt > 0:
                # the retry did not even leave its rest pose: the pill may be moved or tilted
                outcome, note = "missed", "the retry did not start"
                break
            if not verify:
                outcome = "done" if code == 0 else "missed"
                if code == 0:
                    break
                continue
            try:
                # 8 Dec: OpenCV first. The VLM is only asked when OpenCV cannot tell (a white pill on
                # the white holder) - it used to run after every pill and the arm stood still ~4 s.
                after = self.eyes.look(use_vlm=False, fresh_after=moved_at)
                h0 = after.hole(s["hole"])
                if (h0 is not None and h0.occupied and (s.get("color") in PALE or not s.get("color"))
                        and bool(self.opts.get("verify_with_vlm", True))):
                    after = self.eyes.look(use_vlm=True, fresh_after=moved_at)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not check the result: %s", exc)
                outcome = "done" if code == 0 else "missed"
                break
            hole = after.hole(s["hole"])
            spot = parse_spot(s["hole"])
            if spot is not None and getattr(after, "spots_known", False) and any(
                    o.color == s.get("color") and (o.x - spot[0]) ** 2 + (o.y - spot[1]) ** 2 <= 25 ** 2
                    for o in after.spots):
                hole = Hole(name=s["hole"], occupied=True, color=s.get("color"))   # pick-anywhere: still there
            in_bin = None
            if before is not None and self.opts.get("verify_bin", True) and hasattr(self.eyes, "bin_gained"):
                in_bin = self.eyes.bin_gained(before, after, s["bin"], s.get("color"))
            if hole is not None and hole.occupied and not still_holds(hole, s.get("color"), in_bin):
                # 8 Dec: the emptied hole read "white" (glare), the blue pill was already in bin 2 -
                # and the arm went back into the empty hole. Only the SAME pill counts as "still there".
                res["hole_after"] = f"{hole.color or '?'}{'?' if hole.uncertain else ''}"
                hole = Hole(name=s["hole"], occupied=False)
            if hole is not None and hole.occupied:
                outcome = "missed"
                if attempt < self.retries and not self.stopped and not s.get("cancel"):
                    self._say("My arm did not start. Let me try once more." if arm_out == "stalled"
                              else "I missed it. Let me try once more.")
                    continue
                break
            seen = in_bin
            if in_bin is not None or (before is not None and hasattr(self.eyes, "bin_gained")
                                      and self.opts.get("verify_bin", True)):
                res["bin_px"] = [before.bins.get(s["bin"], {}).get(s.get("color"), 0),
                                 after.bins.get(s["bin"], {}).get(s.get("color"), 0)]
            if before is not None and seen is not True and getattr(after, "spots_known", False) \
                    and getattr(before, "spots_known", False) and s.get("color"):
                # not in the bin, but a new pill of this colour lies on the table: it fell there
                new = after.loose(s["color"])
                if len(new) > len(before.loose(s["color"])):
                    res["fell"] = new[-1].place()
                    seen = False
            # 8 Dec: "left its hole, but I cannot see it in bin 1. Please check." for two pills that WERE in
            # the bins (the black mesh hides few pixels). The bin's pixels alone are weak evidence: a
            # warning needs the pill seen fallen elsewhere, or an arm that did not release over a bin.
            dropped = bool(res.get("fell")) or (seen is False and arm_out not in ("done", None))
            outcome = "dropped?" if dropped else "done"
            break
        result = {**s, "outcome": outcome, "attempts": attempts, **res}
        if note:
            result["note"] = note
        self._report(s, result)
        return result

    def _report(self, s: Dict[str, Any], r: Dict[str, Any]) -> None:
        color, out = s.get("color") or "pill", r["outcome"]
        if out == "done":
            # 7 Dec (talk like a person): the plan was said once; during a task of several pills
            # the robot is quiet until "All done." (the app shows every step)
            if not self.brief:
                self._say(f"Done. The {color} pill is in bin {s['bin']}.")
            elif s.get("of", 1) <= 1:
                self._say("Done.")
        elif out == "dropped?" and r.get("fell"):
            self._say(f"The {color} pill fell {r['fell']}, not into bin {s['bin']}. "
                      "Please put it into the bin, or back into a hole.")
        elif out == "dropped?":
            self._say(f"The {color} pill left its hole, but I cannot see it in bin {s['bin']}. Please check.")
        elif out == "missed":
            what = (f"the {color} pill {s['where']}" if s.get("where")
                    else f"the {color} pill from the {s['hole']} hole")
            # stalled = the model never moved the arm off its rest pose
            fail = (f"My arm did not start for {what}." if r.get("arm_outcome") == "stalled"
                    else f"I could not pick up {what}.")
            if self.retry_later and not s.get("late_retry") and not self.stopped:
                with self._cond:
                    others = bool(self.pending)
                    self.pending.append({**{k: v for k, v in s.items() if k not in ("cancel", "epoch")},
                                         "late_retry": True, "queued": True})
                    self._cond.notify_all()
                self._say(fail + " " + ("I go on with the others and try it again at the end." if others
                                        else "Let me try it once more."))
            elif s.get("late_retry"):
                self._say(fail.rstrip(".") + " again.")
            else:
                self._say(fail)
            if s.get("of", 1) <= 1 and (s.get("late_retry") or not self.retry_later):
                self._gave_up([s])                        # a one-pill task: ask at once
        elif out == "estop":
            if getattr(self.arm, "ready", lambda: None)():
                say_safety(self.voice, "My arm is stopped. Say go home when it is safe.")
        else:
            with self._cond:
                self.pending.clear()
            self._say("Something went wrong with the arm. Please check it.")

    # ========================================================== speaking ===
    def describe_queue(self) -> str:
        """'the red pill to bin 2 and the blue pill to bin 1' for the waiting steps."""
        with self._cond:
            items = list(self.pending)
        return _join([f"the {i.get('color') or 'pill'} pill to bin {i['bin']}" for i in items])
