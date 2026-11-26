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
        self.last_end = 0.0

    def is_talking(self, tail_s: float = 0.4) -> bool:
        """True while speaking and for a short echo time after it."""
        return self.speaking.is_set() or time.monotonic() - self.last_end < tail_s

    def say(self, text: str) -> None:
        with self._say_lock:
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
                import sounddevice as sd
                samples, rate = self._kokoro.create(
                    text, voice=str(self.cfg.get("voice", "af_heart")),
                    speed=float(self.cfg.get("speed", 1.0)), lang="en-us")
                sd.play(samples, rate)
                sd.wait()
            elif self.engine == "pyttsx3":
                import pyttsx3
                eng = pyttsx3.init()      # fresh engine each time: reliable on Windows
                female = _female_voice_id(eng)
                if female:
                    eng.setProperty("voice", female)
                eng.setProperty("rate", int(175 * float(self.cfg.get("speed", 1.0))))
                eng.say(text)
                eng.runAndWait()
                eng.stop()
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not speak (%s) - text was printed instead.", exc)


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

    def _say(self, text: str) -> None:
        print(f"robot> {text}")
