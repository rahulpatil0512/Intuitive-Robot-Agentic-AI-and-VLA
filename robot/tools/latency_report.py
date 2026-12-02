"""Phase 4: measure the reply times of the whole robot at the desk (pretend arm, no motors).

    python main.py latency            (about 2 minutes; the robot's voice is made, timed as if it
                                       played, but not sent to the speakers)
    python main.py latency --play     (also play the robot's voice on the speakers)

What is measured, for real spoken sentences (made with the Kokoro voice "am_michael"):
  ears   : Whisper in its OWN process turns the sentence into text
  brain  : the LLM (streamed) until the first sentence of the reply is ready
  mouth  : Kokoro makes the sound of that first sentence (CPU)
  reply start = end of the person's sentence -> the robot's voice starts
  + the ears wait listen.silence_s of quiet to know you finished (added to "felt by you")
  For a pick: end of the sentence -> the hands call arm.move (the pretend arm).
  For "stop" during a move: end of the word -> the emergency stop reaches the arm.
The real arm adds: the VLA's first action chunk, and the time the model waits at rest
before it moves (Phase 3: 1.8 to 18 s; Phase 5 trains this away).
Writes logs/latency_<time>.json.
"""
from __future__ import annotations

import json
import statistics as st
import time
from typing import Any, Callable, Dict, List, Optional

from robot.config import resolve

SCENE = "red,,blue,"                       # top left red, bottom left blue
CHAT = ["Hello robot, how are you today?", "What do you see on the table?",
        "How many pills are in the holder?", "Can you make me a coffee?"]
PICK = "Put the red pill in bin 2."
STOP = "Stop!"
PERSON_VOICE = "am_michael"


def _speech(kokoro: Any, text: str, voice: str):
    import numpy as np
    try:
        samples, rate = kokoro.create(text, voice=voice, speed=1.0, lang="en-us")
    except Exception:  # noqa: BLE001 (that voice is not in the voices file)
        samples, rate = kokoro.create(text, voice="af_heart", speed=1.0, lang="en-us")
    n = int(len(samples) * 16000 / rate)
    idx = np.linspace(0, len(samples) - 1, n).astype(int)
    return samples[idx].astype(np.float32)


def _med(v: List[float]) -> Optional[float]:
    return round(st.median(v), 2) if v else None


def _wait(cond: Callable[[], Any], timeout: float) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = cond()
        if got:
            return got
        time.sleep(0.01)
    return None


def main_from_config(cfg: Dict[str, Any], build_agent: Callable, warmup_cls: Any, hint: str,
                     play: bool = False) -> int:
    from robot.senses.ears import WhisperWorker
    from robot.gpu_plan import gpu_memory, model_url
    from robot.tools.gpu_report import ollama_ps
    from robot.senses.mouth import Mouth
    from robot.brain.session import Session
    from robot.senses.speech import Voice

    voice = Voice(cfg)
    voice.muted = not play          # same code and timing as the real voice, only no sound
    if voice.load() != "kokoro":
        print("[ERROR] the Kokoro voice is needed (it also speaks the test sentences): "
              "python main.py setup-voice")
        return 1
    silence_s = float((cfg.get("listen") or {}).get("silence_s", 0.7))
    print("Making the test sentences (a male Kokoro voice plays 'the person') ...")
    speech = {t: _speech(voice._kokoro, t, PERSON_VOICE) for t in [*CHAT, PICK, STOP]}

    tickets: List[Any] = []
    mouth = Mouth(voice, on_end=tickets.append).start()
    warm = warmup_cls()
    whisper = WhisperWorker(cfg, hint=hint)
    warm.run("Whisper (own process)", whisper.start)
    warm.run("voice", voice.warm)
    t_load = time.monotonic()
    agent = session = None
    rep: Dict[str, Any] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "llm": cfg["llm"]["model"],
                           "listen_silence_s": silence_s, "rows": []}
    try:
        agent = build_agent(cfg, mouth, SCENE, live_on=False, sync=False, warm=warm)
        warm.join()
        rep["load"] = {"report": warm.report(), "all_loaded_s": round(time.monotonic() - t_load, 1),
                       "whisper": {"device": whisper.device, "gpu": whisper.gpu, "load_s": whisper.load_s}}
        print(warm.report())
        if whisper.device == "?":
            print("[ERROR] Whisper did not start:", warm.errors)
            return 1
        arm = agent.hands.arm
        arm.move_s = 4.0                       # a pretend move that takes time, so "stop" can hit it
        moves: List[float] = []
        estops: List[float] = []
        real_move, real_estop = arm.move, arm.estop

        def move(*a: Any, **k: Any) -> Any:
            moves.append(time.monotonic())
            return real_move(*a, **k)

        def estop(reason: str = "") -> None:
            estops.append(time.monotonic())
            real_estop(reason)
        arm.move, arm.estop = move, estop
        session = Session(cfg, agent).start()

        def send(text: str) -> Dict[str, Any]:
            mouth.wait_quiet(30)
            agent.hands.wait_idle(30)
            time.sleep(0.3)
            t_end = time.monotonic()                     # the person's last word
            heard, _ = whisper.transcribe(speech[text])
            t_text = time.monotonic()
            session.submit(heard, "voice", t_end)
            return {"said": text, "heard": heard, "stt_s": round(t_text - t_end, 2), "t_end": t_end,
                    "t_text": t_text}

        def reply_of(row: Dict[str, Any]) -> Dict[str, Any]:
            """The first sentence of the reply (its ticket is complete once it was spoken)."""
            first = _wait(lambda: next((t for t in tickets if t.meta.get("t_heard") == row["t_end"]), None), 30)
            if first is not None:
                began = first.t_audio if first.t_audio is not None else first.t_start
                row.update(reply=first.text, brain_s=round(first.t_start - row["t_text"], 2),
                           voice_synth_s=round(began - first.t_start, 2),
                           reply_start_s=round(began - row["t_end"], 2),
                           felt_by_you_s=round(began - row["t_end"] + silence_s, 2))
            return row

        print("\n--- talking (arm idle) ---")
        for text in CHAT:
            rep["rows"].append({"kind": "chat", **reply_of(send(text))})
        print("\n--- a pick, and 'stop' while the arm moves ---")
        n_moves = len(moves)
        row = send(PICK)
        if _wait(lambda: len(moves) > n_moves, 30):
            row["arm_move_after_speech_end_s"] = round(moves[-1] - row["t_end"], 2)
        _wait(lambda: arm.busy(), 10)
        time.sleep(0.5)                                  # the arm is on its way
        n_stop = len(estops)
        moving = bool(arm.busy())
        t_end = time.monotonic()
        heard, _ = whisper.transcribe(speech[STOP])
        t_text = time.monotonic()
        session.submit(heard, "voice", t_end)
        _wait(lambda: len(estops) > n_stop, 10)
        said = _wait(lambda: next((t for t in tickets if t.t_start and t.t_start > t_end
                                   and t.priority == Mouth.SAFETY), None), 10)
        rep["rows"].append({"kind": "pick", **reply_of(row)})
        srow: Dict[str, Any] = {"kind": "stop", "said": STOP, "heard": heard, "stt_s": round(t_text - t_end, 2),
                                "arm_was_moving": moving}
        if len(estops) > n_stop:
            srow["estop_after_speech_end_s"] = round(estops[-1] - t_end, 2)
            srow["estop_after_text_s"] = round(estops[-1] - t_text, 3)
        if said is not None:
            began = said.t_audio if said.t_audio is not None else said.t_start
            srow.update(reply=said.text, reply_start_s=round(began - t_end, 2))
        rep["rows"].append(srow)
        rep["gpus"] = gpu_memory()
        rep["ollama_ps"] = {k: ollama_ps(model_url(cfg, k)) for k in ("llm", "vlm")}
    finally:
        if session is not None:
            session.close()
        whisper.stop()
        mouth.stop(wait_s=5)
        for close in getattr(agent, "closers", []) if agent is not None else []:
            try:
                close()
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] while closing: {exc}")
    _print(rep)
    out = resolve("logs") / f"latency_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved: {out}")
    return 0


def _print(rep: Dict[str, Any]) -> None:
    print("\n" + "=" * 100)
    print(f"{'kind':<6} {'said':<36} {'Whisper':>8} {'brain':>6} {'Kokoro':>7} {'reply':>6} {'felt':>6}  heard")
    for r in rep["rows"]:
        print(f"{r['kind']:<6} {r['said'][:36]:<36} {r.get('stt_s', ''):>8} {r.get('brain_s', ''):>6} "
              f"{r.get('voice_synth_s', ''):>7} {r.get('reply_start_s', ''):>6} {r.get('felt_by_you_s', ''):>6}  "
              f"{r.get('heard', '')!r}")
    chat = [r for r in rep["rows"] if r["kind"] == "chat" and "reply_start_s" in r]
    rep["summary"] = {
        "chat_reply_start_median_s": _med([r["reply_start_s"] for r in chat]),
        "chat_felt_median_s": _med([r["felt_by_you_s"] for r in chat]),
        "whisper_median_s": _med([r["stt_s"] for r in rep["rows"]]),
        "brain_median_s": _med([r["brain_s"] for r in chat]),
        "kokoro_median_s": _med([r["voice_synth_s"] for r in chat]),
    }
    for r in rep["rows"]:
        if r["kind"] == "pick":
            rep["summary"]["pick_reply_start_s"] = r.get("reply_start_s")
            rep["summary"]["pick_arm_move_after_speech_end_s"] = r.get("arm_move_after_speech_end_s")
        if r["kind"] == "stop":
            rep["summary"]["stop_estop_after_speech_end_s"] = r.get("estop_after_speech_end_s")
            rep["summary"]["stop_reply_start_s"] = r.get("reply_start_s")
    print("-" * 100)
    for k, v in rep["summary"].items():
        print(f"  {k:<40} {v}")
    print("(seconds; 'reply' = end of your sentence -> the robot's voice starts; 'felt' adds the "
          f"{rep['listen_silence_s']} s of quiet the ears wait for)")
