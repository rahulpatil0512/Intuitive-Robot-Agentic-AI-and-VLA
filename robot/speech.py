"""Ears (microphone + Whisper) and voice (Kokoro or pyttsx3).

All heavy imports are inside the methods, so the text-only mode and the tests
work on a machine without a microphone, speakers or GPU.
"""
from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from robot.config import resolve

log = logging.getLogger(__name__)


class Ears:
    """Waits for you to speak, records until you pause, returns the text."""

    def __init__(self, cfg: Dict[str, Any], hint: str = "",
                 mute: Optional[Callable[[], bool]] = None) -> None:
        """mute(): True while the robot itself is talking. Sound heard then is not taken as
        the start of a sentence (the robot must not answer its own announcements)."""
        self.stt, self.audio = cfg["stt"], cfg["audio"]
        self.rate = int(self.audio.get("sample_rate", 16000))
        self.hint = hint
        self.mute = mute
        self.active = False          # True from the first sound of your sentence until it is written down
        self._model = None
        self._device = "cpu"

    def load(self) -> None:
        from faster_whisper import WhisperModel
        size = str(self.stt.get("model_size", "medium"))
        want = str(self.stt.get("device", "auto")).lower()
        if want in ("auto", "cuda"):
            try:
                self._model = WhisperModel(size, device="cuda", compute_type="float16")
                self._device = "cuda"
                return
            except Exception as exc:  # noqa: BLE001
                log.warning("Whisper on GPU failed (%s) - using CPU.", exc)
        self._model = WhisperModel(size, device="cpu", compute_type="int8")
        self._device = "cpu"

    def _to_cpu(self) -> None:
        from faster_whisper import WhisperModel
        self._model = WhisperModel(str(self.stt.get("model_size", "medium")),
                                   device="cpu", compute_type="int8")
        self._device = "cpu"

    def listen(self) -> str:
        try:
            audio = self._record()
            if audio is None:
                return ""
            return self._transcribe(audio)
        finally:
            self.active = False

    def _record(self):
        import numpy as np
        import sounddevice as sd

        block = 512
        per_s = self.rate / block
        silence_blocks = max(1, int(float(self.audio.get("silence_s", 1.0)) * per_s))
        max_blocks = int(float(self.audio.get("max_utterance_s", 12)) * per_s)
        floor = float(self.audio.get("min_rms", 0.010))
        pre = collections.deque(maxlen=int(0.4 * per_s))   # keeps the first syllable
        frames, quiet, loud, started = [], 0, 0, False

        with sd.InputStream(samplerate=self.rate, channels=1, dtype="float32",
                            blocksize=block, device=self.audio.get("input_device")) as stream:
            # measure the room for half a second, then require 3x that level
            noise = [float(np.sqrt(np.mean(stream.read(block)[0] ** 2)))
                     for _ in range(int(0.5 * per_s))]
            threshold = max(floor, 3.0 * float(np.median(noise)))
            while True:
                chunk = stream.read(block)[0].flatten()
                rms = float(np.sqrt(np.mean(chunk ** 2)))
                if not started:
                    if self.mute is not None and self.mute():
                        pre.clear()                     # the robot talks: that is not you
                        loud = 0
                        continue
                    pre.append(chunk)
                    loud = loud + 1 if rms > threshold else 0
                    if loud >= 3:                       # ~100 ms of real sound
                        started, frames = True, list(pre)
                        self.active = True
                    continue
                frames.append(chunk)
                quiet = quiet + 1 if rms <= threshold else 0
                if quiet >= silence_blocks or len(frames) >= max_blocks:
                    break
        audio = np.concatenate(frames) if frames else None
        if audio is None or len(audio) < 0.4 * self.rate:
            return None
        return audio

    def _transcribe(self, audio) -> str:
        if self._model is None:
            self.load()
        kwargs = dict(language=self.stt.get("language") or None, beam_size=5,
                      vad_filter=True, initial_prompt=self.hint or None)
        try:
            segments, _ = self._model.transcribe(audio, **kwargs)
            return " ".join(s.text.strip() for s in segments).strip()
        except Exception as exc:  # noqa: BLE001  (e.g. missing cuDNN DLL on Windows)
            if self._device != "cuda":
                raise
            log.warning("GPU transcription failed (%s) - switching to CPU.", exc)
            self._to_cpu()
            segments, _ = self._model.transcribe(audio, **kwargs)
            return " ".join(s.text.strip() for s in segments).strip()


class _Speaking:
    """One sentence at a time (the agent and the scene announcer share one voice),
    plus a flag the ears use to ignore the robot's own voice."""

    def _init_speaking(self) -> None:
        self._say_lock = threading.Lock()
        self.speaking = threading.Event()
        self._interrupt = threading.Event()
        self.last_end = 0.0
        self.audio_started = 0.0          # monotonic time the sound of the last sentence began
        self.synth_s = 0.0                # how long making that sound took (Kokoro, CPU)

    def stop(self) -> None:
        """Stop the sentence being spoken now (barge-in, emergency stop). Any thread."""
        if self.speaking.is_set():
            self._interrupt.set()
            self._stop_audio()

    def _stop_audio(self) -> None:  # pragma: no cover - overridden where audio plays
        pass

    def is_talking(self, tail_s: float = 0.4) -> bool:
        """True while speaking and for a short echo time after it."""
        return self.speaking.is_set() or time.monotonic() - self.last_end < tail_s

    def say(self, text: str) -> None:
        with self._say_lock:
            self._interrupt.clear()
            self.speaking.set()
            try:
                self._say(text)
            finally:
                self.speaking.clear()
                self.last_end = time.monotonic()

    def _say(self, text: str) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


class Voice(_Speaking):
    """Speaks a sentence and returns when it has finished."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg["tts"]
        self.engine = "none"
        self._kokoro = None
        self._init_speaking()
        # Kokoro makes sound on the CPU (about 0.45 s for "Okay.", 1.5 s for three sentences).
        # So the sound is made sentence by sentence in a helper thread: the first sentence
        # plays while the next ones are being made (prepare() starts that even earlier).
        self._pool = None
        self._ready: Dict[str, list] = {}          # sentence -> [Future, ...] (made in advance)
        self._ready_lock = threading.Lock()
        self._fixed: Dict[str, Any] = {}           # FIXED sentence -> (samples, rate), made by warm()
        self.muted = False          # True: everything as usual, only no sound (latency measurement)

    # Sentences the robot says often, above all the safety ones: made once at the start, so
    # "I stopped." plays at once (measured: 1.3 s after "stop" when it was made on demand).
    FIXED = ("I stopped.", "I am not moving.", "My arm is stopped.", "Say go home when it is safe.",
             "Okay.", "Okay, I am waiting.", "Say continue when you are ready.", "Okay, I continue.")

    # ---------------------------------------------------- made in advance --
    @staticmethod
    def parts(text: str) -> list:
        """The pieces that are made one by one: the sentences, and a long sentence (more than
        10 words) once more at its first comma / "and" / "but" ... so its first piece is ready
        sooner. "I see a red pill in the top left hole and a blue pill in the bottom left hole."
        -> ["I see a red pill in the top left hole,", "and a blue pill in the bottom left hole."]
        (the comma makes the voice pause there as a person would)."""
        import re
        out = []
        for s in (x.strip() for x in re.split(r"(?<=[.!?])\s+", str(text))):
            if not s:
                continue
            if len(s.split()) > 10:
                for m in re.finditer(r",\s+|\s+(?=(?:and|but|because|so|then|or)\s)", s):
                    left, right = s[:m.start()].strip(), s[m.end():].strip()
                    if len(left.split()) >= 4 and len(right.split()) >= 3:
                        out += [left.rstrip(",") + ",", right]
                        break
                else:
                    out.append(s)
            else:
                out.append(s)
        return out

    def _make(self, part: str):
        return self._kokoro.create(part, voice=str(self.cfg.get("voice", "af_heart")),
                                   speed=float(self.cfg.get("speed", 1.0)), lang="en-us")

    def prepare(self, text: str) -> None:
        """Start making the sound of this text now, in the helper thread (never blocks)."""
        if self.engine != "kokoro":
            return
        self._prepare_parts(self.parts(text))

    def _prepare_parts(self, parts: list) -> None:
        from concurrent.futures import ThreadPoolExecutor
        with self._ready_lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-make")
            for p in parts:
                if p not in self._fixed:
                    self._ready.setdefault(p, []).append(self._pool.submit(self._make, p))

    def _take(self, part: str):
        with self._ready_lock:
            futures = self._ready.get(part) or []
            fut = futures.pop(0) if futures else None
            if not futures:
                self._ready.pop(part, None)
        return fut

    def forget(self, text: str) -> None:
        """A queued sentence was dropped: do not make (or keep) its sound."""
        for p in self.parts(text):
            fut = self._take(p)
            if fut is not None:
                fut.cancel()

    def close(self) -> None:
        with self._ready_lock:
            for futures in self._ready.values():
                for f in futures:
                    f.cancel()
            self._ready.clear()
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False)

    def load(self) -> str:
        want = str(self.cfg.get("engine", "auto")).lower()
        if want in ("auto", "kokoro"):
            model = resolve(str(self.cfg.get("kokoro_model", "")))
            voices = resolve(str(self.cfg.get("kokoro_voices", "")))
            if model.is_file() and voices.is_file():
                try:
                    from kokoro_onnx import Kokoro
                    # "words count mismatch" after every sentence: harmless phonemizer noise
                    logging.getLogger("phonemizer").setLevel(logging.ERROR)
                    self._kokoro = Kokoro(str(model), str(voices))
                    self.engine = "kokoro"
                    return self.engine
                except Exception as exc:  # noqa: BLE001
                    log.warning("Kokoro could not start (%s).", exc)
            elif want == "kokoro":
                log.warning("Kokoro model files not found in %s", model.parent)
        if want in ("auto", "kokoro", "pyttsx3"):
            try:
                import pyttsx3  # noqa: F401
                self.engine = "pyttsx3"
                return self.engine
            except Exception as exc:  # noqa: BLE001
                log.warning("pyttsx3 not available (%s).", exc)
        self.engine = "none"
        return self.engine

    def _say(self, text: str) -> None:
        print(f"robot> {text}")
        try:
            if self.engine == "kokoro":
                self._say_kokoro(text)
            elif self.engine == "pyttsx3":
                import pyttsx3
                eng = pyttsx3.init()      # fresh engine each time: reliable on Windows
                female = _female_voice_id(eng)
                if female:
                    eng.setProperty("voice", female)
                eng.setProperty("rate", int(175 * float(self.cfg.get("speed", 1.0))))
                self.audio_started = time.monotonic()
                eng.say(text)
                eng.runAndWait()
                eng.stop()
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not speak (%s) - text was printed instead.", exc)

    def _say_kokoro(self, text: str) -> None:
        import sounddevice as sd
        parts = self.parts(text) or [str(text)]
        t0 = time.monotonic()
        first = self._take(parts[0])                    # made in advance (prepare), or make it now
        with self._ready_lock:
            missing = [p for p in parts[1:] if p not in self._ready]
        if missing:
            self._prepare_parts(missing)                # the rest is made while the first one plays
        for i, part in enumerate(parts):
            fut = first if i == 0 else self._take(part)
            if self._interrupt.is_set():
                if fut is not None:
                    fut.cancel()
                continue                                # drop the rest of this text
            audio = self._audio(part, fut)
            if audio is None:                           # interrupted while it was being made
                continue
            samples, rate = audio
            if i == 0:
                self.synth_s = round(time.monotonic() - t0, 3)
                self.audio_started = time.monotonic()
            if self._interrupt.is_set():
                continue
            if not self.muted:
                sd.play(samples, rate)
            # wait in small steps so stop() can cut the sentence off (barge-in)
            end = time.monotonic() + len(samples) / float(rate) + 0.05
            while time.monotonic() < end and not self._interrupt.is_set():
                time.sleep(0.02)
            if self.muted:
                continue
            if self._interrupt.is_set():
                sd.stop()
            else:
                sd.wait()

    def _audio(self, part: str, fut: Any):
        """(samples, rate) of one piece: a fixed one, the one made in advance, or made now.
        None if stop() came while waiting for it (a safety sentence must not wait)."""
        from concurrent.futures import TimeoutError as FutureTimeout
        if part in self._fixed:
            if fut is not None:
                fut.cancel()
            return self._fixed[part]
        if fut is None:
            return self._make(part)
        while True:
            try:
                return fut.result(timeout=0.02)
            except FutureTimeout:
                if self._interrupt.is_set():
                    fut.cancel()
                    return None

    def _stop_audio(self) -> None:
        if self.engine == "kokoro":
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:  # noqa: BLE001
                pass

    def warm(self) -> float:
        """Make one sentence without playing it (the first one is slow). Returns seconds."""
        t0 = time.monotonic()
        if self.engine == "kokoro":
            # several lengths: the first sentence of a NEW length is slow (0.94 s instead of 0.6 s)
            for text in ("Hello.", "I am fine, thank you!",
                         "I see a red pill in the top left hole and a blue pill in the bottom left hole."):
                try:
                    self._make(text)
                except Exception as exc:  # noqa: BLE001
                    log.warning("Kokoro warm-up failed (%s).", exc)
                    return round(time.monotonic() - t0, 2)
            for text in self.FIXED:
                try:
                    self._fixed[text] = self._make(text)
                except Exception as exc:  # noqa: BLE001
                    log.warning("Kokoro could not make %r (%s).", text, exc)
        return round(time.monotonic() - t0, 2)


def _female_voice_id(engine) -> Optional[str]:
    """Pick an American female system voice (Windows: 'Zira') if there is one."""
    try:
        voices = engine.getProperty("voices") or []
    except Exception:  # noqa: BLE001
        return None
    for wanted in ("zira", "aria", "jenny", "samantha", "female", "hazel", "susan"):
        for v in voices:
            if wanted in f"{getattr(v, 'name', '')} {getattr(v, 'id', '')}".lower():
                return v.id
    return None


KOKORO_FILES = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
                        "model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
                       "model-files-v1.0/voices-v1.0.bin",
}


def download_voice(cfg: Dict[str, Any]) -> bool:
    """Download the two Kokoro voice files into the models folder (about 340 MB)."""
    import urllib.request
    folder = resolve(str(cfg["tts"].get("kokoro_model", "models/kokoro-v1.0.onnx"))).parent
    folder.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, url in KOKORO_FILES.items():
        target = folder / name
        if target.is_file() and target.stat().st_size > 1_000_000:
            print(f"  already there: {target}")
            continue
        print(f"  downloading {name} ... (this can take a few minutes)")
        try:
            tmp = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(target)
            print(f"  saved: {target}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  FAILED ({exc}). Download it by hand from:\n    {url}\n  and put it in {folder}")
    return ok


class Silent(_Speaking):
    """Used in text mode and in tests: prints instead of speaking."""
    engine = "none"

    def __init__(self) -> None:
        self._init_speaking()

    def load(self) -> str:
        return self.engine

    def warm(self) -> float:
        return 0.0

    def _say(self, text: str) -> None:
        self.audio_started = time.monotonic()
        print(f"robot> {text}")
