"""The ears (Phase 4): the microphone is always on, also while the arm moves and the robot talks.

  microphone -> VAD (cuts your speech into utterances) -> Whisper (own PROCESS, own GPU)
             -> filters (own voice? noise? not for the robot?) -> on_text(text)

Why Whisper runs in its own process: in Phase 2 Whisper inside the robot program made the
VLA's inference 62 % slower (both fight for Python's lock). A separate process cannot.

Not hearing itself, three layers:
  1. VAD: while the robot talks, the start level is raised above the robot's own voice
     (measured on the fly). Only clearly louder speech counts: that is YOU interrupting
     (barge-in -> the robot stops talking).
  2. Text: a transcript that is (almost) a sentence the robot just said is dropped.
  3. Whisper's own no-speech check drops noise "words" (motor hum -> "Thank you.").
A headset microphone is still the most reliable answer in a noisy lab.
"""
from __future__ import annotations

import collections
import difflib
import logging
import multiprocessing as mp
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger(__name__)


# ======================================================== quick commands ===
_STOP = re.compile(r"^(?:please |hey |robot,? )*(?:stop|halt|freeze|emergency stop|stop stop)"
                   r"(?: it| now| that| moving| the arm| robot| please| right now)*$")
_PAUSE = re.compile(r"^(?:please |robot,? )*(?:wait|pause|hold on|hold it|one moment|wait a moment|wait please)"
                    r"(?: please| a second| a moment)?$")
_RESUME = re.compile(r"^(?:please |robot,? |okay |ok )*(?:continue|go on|resume|carry on|keep going|go ahead)"
                     r"(?: please)?$")


def _plain(text: str) -> str:
    t = re.sub(r"[^a-z ]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", t).strip()


def _words(text: str) -> str:
    """Like _plain, but digits stay: Whisper writes "two" as "2." (2 Dec: the answer "2." to
    "which bin?" was dropped as "nothing understood")."""
    t = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", t).strip()


_STOP_ANYWHERE = re.compile(r"\b(?:stop|halt|freeze|emergency)\b")
# Whisper hears "top left" / "top right" as "stop left" / "stop right" (robot test 2 Dec:
# "Stop right to bin 1", "Stop. Left pill in bin 2"). Only used while the arm is NOT moving:
# then there is nothing to stop and the sentence was a command. "stop right now / there /
# away" is a real stop and is never changed.
_TOP_MISHEARD = re.compile(r"\b(?:stop|stopped|stops)\b[\s,.!-]*\b(left|right)\b(?!\s+(?:now|there|away|here)\b)")


def fix_top_misheard(text: str) -> str:
    """'Stop right to bin 1' -> 'top right to bin 1' (call only while the arm is idle)."""
    return _TOP_MISHEARD.sub(lambda m: f"top {m.group(1)}", (text or "").lower(), count=2)


def quick_command(text: str) -> Optional[str]:
    """'stop' / 'pause' / 'resume', else None. Decided here, without the LLM, so "stop" works
    at once even if the LLM is slow or Ollama is down.
    STOP: the word ANYWHERE in the sentence ("Start. Stop.", "put it in bin 2 and stop", even
    "don't stop" - a misheard "Don't! Stop!" must stop, an extra stop is harmless). Found 27 Nov:
    "Start. Stop." went to the LLM, which planned a move. 'pause' / 'resume' only as short
    commands ("wait, put red in bin 1" is a normal request)."""
    t = _plain(text)
    if not t:
        return None
    if _STOP_ANYWHERE.search(t):
        return "stop"
    if len(t.split()) > 5:
        return None
    if _STOP.match(t):
        return "stop"
    if _PAUSE.match(t):
        return "pause"
    if _RESUME.match(t):
        return "resume"
    return None


# ================================================================ filters ===
HALLUCINATIONS = {"thank you", "thanks for watching", "thank you for watching", "you", "bye bye bye",
                  "subtitles by the amara org community", "please subscribe"}
# sounds, not words: "Uh." got the answer "Uh, what can I help you with now?" (2 Dec)
FILLERS = {"uh", "um", "umm", "uhm", "hmm", "hm", "mm", "mmm", "mhm", "ah", "oh", "eh", "er", "erm",
           "uh huh", "huh", "ha", "aha", "hmm hmm", "uh uh", "oh oh"}


def is_own_voice(text: str, robot_said: List[str], ratio: float = 0.75) -> bool:
    """True if the transcript is (nearly) something the robot said WHILE the person spoke.

    robot_said must only hold the sentences the robot was saying during the utterance (see
    Mouth.spoken_between). Before 2 Dec it was everything of the last 15 s with a 0.6 match,
    which dropped real commands: "Don't put the top left pill in bin 1" after the robot said
    "I will put it in bin 1", and "Go home when it is safe" right after the robot suggested it.
    """
    t = _plain(text)
    if not t:
        return False
    for s in robot_said:
        r = _plain(s)
        if not r:
            continue
        if len(t.split()) >= 3 and t in r:
            return True
        if difflib.SequenceMatcher(None, t, r).ratio() >= ratio:
            return True
    return False


def strip_wake_word(text: str, words: List[str]) -> Optional[str]:
    """'robot, put the red pill ...' -> 'put the red pill ...'; None if no wake word."""
    t = (text or "").strip()
    low = t.lower()
    for w in sorted(words, key=len, reverse=True):
        m = re.match(rf"^\W*(?:hey |hello |ok |okay )?{re.escape(w.lower())}\b[\s,.:!]*", low)
        if m:
            return t[m.end():].strip()
    return None


# =================================================================== VAD ===
@dataclass
class Utterance:
    audio: Any
    t_start: float
    t_end: float                    # time.monotonic() when the speech ended (silence detected)
    barge_in: bool = False          # started while the robot was talking
    peak_rms: float = 0.0
    gated: bool = False             # push-to-talk: spoken while NOT pressed (only "stop" counts)


@dataclass
class VADConfig:
    rate: int = 16000
    block: int = 512
    start_factor: float = 3.0       # speech = this much louder than the room
    min_rms: float = 0.010
    silence_s: float = 0.7          # this much quiet ends the utterance
    min_speech_s: float = 0.4
    max_s: float = 14.0
    pre_s: float = 0.3              # keep a little audio from before the start (first syllable)
    start_blocks: int = 3           # ~100 ms of loud sound to start
    barge_in: bool = True           # allow interrupting the robot
    barge_factor: float = 2.5       # while the robot talks: this much louder than its own voice
    barge_confirm_s: float = 0.3    # ... for this long without a break (27 Nov: 0.1 s cut sentences
                                    # off on the robot's own louder words / short noises)


def vad_config(cfg: Dict[str, Any]) -> VADConfig:
    a = dict(cfg.get("audio") or {})
    li = dict(cfg.get("listen") or {})
    return VADConfig(rate=int(a.get("sample_rate", 16000)),
                     silence_s=float(li.get("silence_s", a.get("silence_s", 0.7))),
                     max_s=float(a.get("max_utterance_s", 14)), min_rms=float(a.get("min_rms", 0.010)),
                     barge_in=bool(li.get("barge_in", True)),
                     barge_factor=float(li.get("barge_factor", 2.5)),
                     barge_confirm_s=float(li.get("barge_confirm_s", 0.3)),
                     start_factor=float(li.get("start_factor", 3.0)))


class VAD:
    """Energy voice-activity detection with a room level that follows slow noise (motors, fans)."""

    def __init__(self, c: VADConfig) -> None:
        self.c = c
        per_s = c.rate / c.block
        self.silence_blocks = max(1, int(c.silence_s * per_s))
        self.max_blocks = int(c.max_s * per_s)
        self.min_blocks = int(c.min_speech_s * per_s)
        self.pre: collections.deque = collections.deque(maxlen=max(1, int(c.pre_s * per_s)))
        self.floor: Optional[float] = None       # room level (RMS) without speech
        self.echo = 0.0                           # level of the robot's own voice at the mic
        self.frames: List[Any] = []
        self.started = False
        self.loud = 0
        self.quiet = 0
        self.t_start = 0.0
        self.barge = False
        self.barge_started = False
        self.talk_blocks = 0
        self.warm_blocks = max(1, int(0.4 * per_s))   # 0.4 s of the robot's voice before a barge-in counts
        self.barge_blocks = max(c.start_blocks, int(round(c.barge_confirm_s * per_s)))
        self.last_drop = ""                       # why the last started sound was not an utterance
        self.peak = 0.0
        self.threshold = c.min_rms

    def level(self, talking: bool) -> float:
        base = max(self.c.min_rms, self.c.start_factor * (self.floor if self.floor is not None else self.c.min_rms))
        if talking:
            return max(base, self.c.barge_factor * self.echo)
        return base

    def feed(self, chunk: Any, rms: float, talking: bool, now: float) -> Optional[Utterance]:
        """One block of audio. Returns an Utterance when one has just ended.
        On a barge-in start, .barge_started is set True for the caller to act on."""
        self.barge_started = False
        self.talk_blocks = self.talk_blocks + 1 if talking else 0
        if not self.started:
            if talking and self.talk_blocks <= self.warm_blocks:
                # the robot just started a sentence: first learn how loud its voice is here
                self.echo = max(self.echo, 0.7 * self.echo + 0.3 * rms)
                self.pre.clear()
                self.loud = 0
                return None
            thr = self.level(talking)
            if rms <= thr:                       # learn only from blocks that are not speech
                if talking:
                    # how loud the robot's own voice is at the microphone (smoothed)
                    a = 0.2 if rms > self.echo else 0.05
                    self.echo = (1 - a) * self.echo + a * rms
                else:
                    # the room level follows slowly (motor noise rises -> the start level rises)
                    self.floor = rms if self.floor is None else 0.97 * self.floor + 0.03 * rms
            if not talking:
                self.echo *= 0.98
            if talking and not self.c.barge_in:
                self.pre.clear()
                self.loud = 0
                return None
            self.pre.append(chunk)
            self.loud = self.loud + 1 if rms > thr else 0
            if self.loud >= (self.barge_blocks if talking else self.c.start_blocks):
                self.started, self.frames = True, list(self.pre)
                self.quiet, self.peak, self.threshold = 0, rms, thr
                self.t_start = now - len(self.frames) * self.c.block / self.c.rate
                self.barge = bool(talking)
                self.barge_started = self.barge
            return None
        self.frames.append(chunk)
        self.peak = max(self.peak, rms)
        # end of speech: quiet relative to the level at the start (not to the robot's voice)
        end_level = max(self.c.min_rms, self.c.start_factor * (self.floor or self.c.min_rms))
        self.quiet = self.quiet + 1 if rms <= end_level else 0
        if self.quiet >= self.silence_blocks or len(self.frames) >= self.max_blocks:
            frames, barge, t0, peak = self.frames, self.barge, self.t_start, self.peak
            speech_blocks = len(frames) - self.quiet
            self.started, self.frames, self.loud, self.quiet = False, [], 0, 0
            self.pre.clear()
            if speech_blocks < self.min_blocks:
                self.last_drop = "too short"
                return None
            self.last_drop = ""
            import numpy as np
            return Utterance(np.concatenate(frames), t0, now, barge, peak)
        return None


# ============================================================ Whisper ===
def _whisper_main(stt: Dict[str, Any], gpu: Optional[int], req: "mp.Queue", res: "mp.Queue") -> None:
    """Runs in its OWN process: load Whisper once, then transcribe whatever comes in."""
    import signal
    # Ctrl+C in the console reaches this process too and printed a long traceback (27 Nov).
    # The main program ends this process itself, so ignore Ctrl+C here.
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):
        pass
    if gpu is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    t0 = time.monotonic()
    try:
        model, device = _load_whisper(stt, gpu is not None)
    except Exception as exc:  # noqa: BLE001
        res.put(("error", f"{type(exc).__name__}: {exc}", 0.0))
        return
    # warm-up: the first transcription is slow (measured 2.2 s instead of 0.4 s). Do it now,
    # on a second of quiet noise, without the VAD (it would skip the noise and warm nothing).
    try:
        import numpy as np
        noise = (np.random.default_rng(0).standard_normal(16000) * 0.003).astype(np.float32)
        list(model.transcribe(noise, language=stt.get("language") or "en", beam_size=5,
                              vad_filter=False)[0])
    except Exception:  # noqa: BLE001 (e.g. a missing cuDNN DLL: fall back like _transcribe does)
        if device == "cuda":
            try:
                model, device = _load_whisper(stt, False)
            except Exception as exc:  # noqa: BLE001
                res.put(("error", f"{type(exc).__name__}: {exc}", 0.0))
                return
    res.put(("ready", device, round(time.monotonic() - t0, 2)))
    while True:
        item = req.get()
        if item is None:
            return
        rid, audio, hint = item
        t1 = time.monotonic()
        try:
            text = _transcribe(model, audio, stt, hint)
        except Exception as exc:  # noqa: BLE001 (e.g. a missing cuDNN DLL on Windows)
            if device == "cuda":
                model, device = _load_whisper(stt, False)
                text = _transcribe(model, audio, stt, hint)
            else:
                text = ""
                log.warning("transcription failed: %s", exc)
        res.put((rid, text, round(time.monotonic() - t1, 3)))


def _load_whisper(stt: Dict[str, Any], gpu: bool):
    from faster_whisper import WhisperModel
    size = str(stt.get("model_size", "medium"))
    if gpu and str(stt.get("device", "auto")).lower() in ("auto", "cuda"):
        try:
            return WhisperModel(size, device="cuda", compute_type="float16"), "cuda"
        except Exception:  # noqa: BLE001
            pass
    return WhisperModel(size, device="cpu", compute_type="int8"), "cpu"


def _transcribe(model: Any, audio: Any, stt: Dict[str, Any], hint: str) -> str:
    segments, _ = model.transcribe(audio, language=stt.get("language") or None, beam_size=5,
                                   vad_filter=True, initial_prompt=hint or None)
    keep = []
    for s in segments:
        # Whisper's own check: very likely no speech AND a poor guess -> noise, not words
        if getattr(s, "no_speech_prob", 0.0) > 0.6 and getattr(s, "avg_logprob", 0.0) < -1.0:
            continue
        keep.append(s.text.strip())
    return " ".join(keep).strip()


class WhisperWorker:
    """Whisper in a separate process (spawn), on the GPU from config.yaml (gpus.whisper)."""

    def __init__(self, cfg: Dict[str, Any], hint: str = "") -> None:
        from robot.gpu_plan import _gpu
        self.stt = dict(cfg.get("stt") or {})
        self.gpu = _gpu((cfg.get("gpus") or {}).get("whisper")) if cfg.get("gpus") else None
        if str(self.stt.get("device", "auto")).lower() == "cpu":
            self.gpu = None
        self.hint = hint
        self.device = "?"
        self.load_s = 0.0
        self._ctx = mp.get_context("spawn")
        self._req = self._ctx.Queue()
        self._res = self._ctx.Queue()
        self._proc = None
        self._lock = threading.Lock()
        self._ids = 0

    def start(self, timeout: float = 180.0) -> Dict[str, Any]:
        self._proc = self._ctx.Process(target=_whisper_main, args=(self.stt, self.gpu, self._req, self._res),
                                       name="whisper", daemon=True)
        self._proc.start()
        kind, info, secs = self._res.get(timeout=timeout)
        if kind != "ready":
            raise RuntimeError(f"Whisper could not start: {info}")
        self.device, self.load_s = info, secs
        return {"device": info, "load_s": secs, "gpu": self.gpu}

    def transcribe(self, audio: Any, timeout: float = 30.0):
        """(text, seconds) - one request at a time."""
        with self._lock:
            self._ids += 1
            rid = self._ids
            self._req.put((rid, audio, self.hint))
            while True:
                got = self._res.get(timeout=timeout)
                if got[0] == rid:
                    return got[1], got[2]

    def stop(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            try:
                self._req.put(None)
                self._proc.join(timeout=5)
            finally:
                if self._proc.is_alive():
                    self._proc.terminate()


# ============================================================== listening ===
_FOR_ROBOT = re.compile(r"\b(?:robot|pills?|bins?|holes?|holder|pick|put|move|place|sort|hear me|"
                       r"can you (?:see|hear|do|pick|put|move))\b")


@dataclass
class Heard:
    text: str
    t_end: float                     # end of speech (monotonic)
    stt_s: float = 0.0               # Whisper time
    barge_in: bool = False
    dropped: str = ""                # why it was not passed on ("own voice", "noise", ...)
    extra: Dict[str, Any] = field(default_factory=dict)
    t_start: Optional[float] = None  # start of speech (monotonic)


class ListeningEars:
    """Always-on microphone thread + transcription thread."""

    def __init__(self, cfg: Dict[str, Any], transcriber: Any, on_heard: Callable[[Heard], None],
                 is_talking: Callable[[], bool] = lambda: False,
                 robot_said: Callable[[], List[str]] = lambda: [],
                 on_barge_in: Optional[Callable[[], None]] = None,
                 log_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
                 on_false_barge_in: Optional[Callable[[], None]] = None) -> None:
        self.cfg = cfg
        self.vc = vad_config(cfg)
        self.transcriber = transcriber
        self.on_heard = on_heard
        self.is_talking = is_talking
        self.robot_said = robot_said
        self.on_barge_in = on_barge_in
        # a barge-in that was not you after all (too short, own voice, noise): the robot says
        # the cut sentence again (mouth.repeat_interrupted)
        self.on_false_barge_in = on_false_barge_in
        self.log_event = log_event
        self.vad = VAD(self.vc)
        self.active = False                       # True while the person is speaking
        self.muted = False                        # the app's microphone button (stop always works by key/button)
        self.level = 0.0                          # last microphone level (RMS), for the app's meter
        # 8 Dec - push-to-talk (listen.push_to_talk): the robot only takes what you say while you hold
        # the talk key / button (or within tap_window_s after a short tap). "Stop" is ALWAYS heard,
        # pressed or not. The robot logs showed dozens of noise snippets it tried to understand.
        lc = dict(cfg.get("listen") or {})
        self.ptt = bool(lc.get("push_to_talk", False))
        self.tap_s = float(lc.get("tap_s", 0.35))              # a press shorter than this = a tap
        self.tap_window_s = float(lc.get("tap_window_s", 6.0))  # after a tap: start speaking within this
        self.stop_max_s = float(lc.get("ptt_stop_max_s", 3.5))  # not pressed: only short speech is checked
        self.on_not_pressed: Optional[Callable[[str], None]] = None   # a sentence said without pressing
        self._hint_t = -1e9
        self._held = False
        self._press_t = 0.0
        self._open_until = -1e9
        self._utt_open = False
        self._work: "queue.Queue" = queue.Queue()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self.error = ""

    # ------------------------------------------------------- push-to-talk --
    def press(self, now: Optional[float] = None) -> None:
        """The talk key / button went down: listen now (and the robot stops talking)."""
        now = time.monotonic() if now is None else now
        was = self._held
        if was:
            return                                     # key repeat while held
        self._held, self._press_t = True, now
        if not was and self.on_barge_in is not None and self.is_talking():
            try:
                self.on_barge_in()                     # you want to speak: the robot stops talking
            except Exception:  # noqa: BLE001
                log.exception("barge-in failed")

    def release(self, now: Optional[float] = None) -> None:
        """The talk key / button went up. A short tap opens the microphone for tap_window_s; after a
        hold, a little grace lets the sentence you are finishing end normally."""
        now = time.monotonic() if now is None else now
        if not self._held:
            return
        self._held = False
        tap = now - self._press_t < self.tap_s
        self._open_until = now + (self.tap_window_s if tap else 0.8)

    def tap(self, now: Optional[float] = None) -> None:
        """One key press without a release event (the live window): listen for one sentence."""
        now = time.monotonic() if now is None else now
        self.press(now)
        self.release(now)

    def is_open(self, now: Optional[float] = None) -> bool:
        if not self.ptt:
            return True
        now = time.monotonic() if now is None else now
        return self._held or now <= self._open_until

    def start(self) -> "ListeningEars":
        for name, fn in (("ears-mic", self._mic_loop), ("ears-stt", self._stt_loop)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def stop(self) -> None:
        self._stop.set()
        self._work.put(None)
        for t in self._threads:
            t.join(timeout=3)

    def _mic_loop(self) -> None:
        try:
            import numpy as np
            import sounddevice as sd
            device = (self.cfg.get("audio") or {}).get("input_device")
            with sd.InputStream(samplerate=self.vc.rate, channels=1, dtype="float32",
                                blocksize=self.vc.block, device=device) as stream:
                while not self._stop.is_set():
                    chunk = stream.read(self.vc.block)[0].flatten()
                    rms = float(np.sqrt(np.mean(chunk ** 2)))
                    self.process_block(chunk, rms, time.monotonic())
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("microphone stopped")

    def process_block(self, chunk: Any, rms: float, now: float) -> None:
        """One block of microphone audio (the tests call this directly)."""
        self.level = rms
        if self.muted:
            if self.vad.started or self.active:
                self.vad = VAD(self.vc)               # forget a half-heard sentence
                self.active = False
            return
        talking = bool(self.is_talking())
        utt = self.vad.feed(chunk, rms, talking, now)
        if self.vad.started and self.is_open(now):
            self._utt_open = True                     # (part of) this sentence was spoken while pressed
        if self.vad.started and not self.active:
            self.active = True
            if getattr(self.vad, "barge_started", False) and self.is_open(now):
                self._event("barge_in", {"rms": round(rms, 4), "robot_voice_rms": round(self.vad.echo, 4),
                                         "threshold": round(self.vad.threshold, 4)})
                if self.on_barge_in is not None:
                    self.on_barge_in()                   # you started talking: the robot stops
        if utt is not None:
            self.active = False
            if self.ptt:
                utt.gated = not self._utt_open
                if self._utt_open and not self._held:
                    self._open_until = -1e9           # a tap = one sentence
            self._utt_open = False
            self._work.put(utt)
        elif not self.vad.started:
            if self.active and self.vad.barge:          # a barge-in that ended too short to be speech
                self._event("barge_in_false", {"why": self.vad.last_drop or "too short"})
                self._false_barge()
            self.active = False

    def _event(self, kind: str, data: Dict[str, Any]) -> None:
        if self.log_event is not None:
            try:
                self.log_event(kind, data)
            except Exception:  # noqa: BLE001
                log.exception("log failed")

    def _false_barge(self) -> None:
        if self.on_false_barge_in is not None:
            try:
                self.on_false_barge_in()
            except Exception:  # noqa: BLE001
                log.exception("repeating the cut sentence failed")

    def _stt_loop(self) -> None:
        while not self._stop.is_set():
            utt = self._work.get()
            if utt is None:
                return
            gated = bool(getattr(utt, "gated", False))
            if gated and utt.t_end - utt.t_start > self.stop_max_s:
                # push-to-talk, not pressed, and too long to be "stop": not even transcribed
                if self.log_event is not None:
                    self.log_event("heard", {"text": "", "dropped": "push-to-talk: not pressed",
                                             "speech_s": round(utt.t_end - utt.t_start, 2)})
                continue
            try:
                text, secs = self.transcriber.transcribe(utt.audio)
            except Exception as exc:  # noqa: BLE001
                log.warning("transcription failed: %s", exc)
                continue
            heard = self.judge(Heard(text=text, t_end=utt.t_end, stt_s=secs, barge_in=utt.barge_in,
                                     t_start=utt.t_start))
            if gated and not heard.dropped and quick_command(heard.text) != "stop":
                heard.dropped = "push-to-talk: not pressed (only stop is heard)"
                # 8 Dec robot test: "Can you hear me?" got no answer at all. Tell the person once a
                # minute how to talk to the robot (only for a real sentence, not a noise word)
                now = time.monotonic()
                # 10 Dec: most unpressed sentences were the person talking to colleagues - only a
                # sentence about the robot's world gets the hint, and at most every 2 minutes
                if (self.on_not_pressed is not None and len(_words(heard.text).split()) >= 2
                        and _FOR_ROBOT.search(_words(heard.text)) and now - self._hint_t > 120.0):
                    self._hint_t = now
                    try:
                        self.on_not_pressed(heard.text)
                    except Exception:  # noqa: BLE001
                        log.exception("push-to-talk hint failed")
            if self.log_event is not None:
                self.log_event("heard", {"text": heard.text, "stt_s": heard.stt_s, "barge_in": heard.barge_in,
                                         "dropped": heard.dropped,
                                         "speech_s": round(utt.t_end - utt.t_start, 2)})
            if heard.dropped and heard.barge_in:         # it stopped the robot, but it was not you
                self._false_barge()
            if not heard.dropped:
                self.on_heard(heard)

    def _said_during(self, h: Heard) -> List[str]:
        """What the robot was saying while this utterance was spoken."""
        t1 = h.t_end
        t0 = h.t_start if h.t_start is not None else t1 - 3.0
        try:
            return list(self.robot_said(t0, t1))
        except TypeError:                         # a plain robot_said() (tests, older callers)
            return list(self.robot_said())

    def judge(self, h: Heard) -> Heard:
        t = _words(h.text)
        if not t:
            h.dropped = "nothing understood"
        elif t in HALLUCINATIONS:
            h.dropped = "noise (typical Whisper guess)"
        elif t in FILLERS:
            h.dropped = "filler sound"
        elif quick_command(h.text) is None and is_own_voice(h.text, self._said_during(h)):
            h.dropped = "own voice"
        return h
