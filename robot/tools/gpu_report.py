"""Measure GPU memory and speed of every model, alone and while the others are busy.

    python main.py gpu-report               (about 5-10 minutes, no robot, no training)

Parts:
  vla      smolVLA on its GPU: memory, inference time (on a recorded frame)
  llm      Ollama text model on its GPU: memory, time to first word, words per second
  vlm      Ollama vision model: memory, time for one hole picture
  whisper  speech-to-text: memory, time for a 3 s sentence (spoken by Kokoro)
  load     the VLA's inference time while the LLM / Whisper / VLM work at the same time

Writes logs/gpu_report_<time>.json and prints a table. Uses the GPUs of config.yaml (gpus).
"""
from __future__ import annotations

import json
import statistics as st
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from robot.config import resolve
from robot.gpu_plan import OllamaServers, gpu_memory, plan

PLAN_PROMPT = ("You control a robot arm that moves pills from a holder with 4 holes into 2 bins. "
               "Holes: top left = red, top right = red, bottom left = blue, bottom right = red. "
               "User: pick all the red pills, put 2 in bin 1 and one in bin 2. "
               'Reply with JSON: {"say": "...", "steps": [{"hole": "...", "bin": 1}]}')


def _mem() -> Dict[int, int]:
    return {g["index"]: g["used_mib"] for g in gpu_memory()}


def _med(v: List[float]) -> Optional[float]:
    return round(st.median(v), 1) if v else None


def _p90(v: List[float]) -> Optional[float]:
    if not v:
        return None
    s = sorted(v)
    return round(s[min(len(s) - 1, int(0.9 * len(s)))], 1)


# ------------------------------------------------------------------- VLA ----
class VLABench:
    def __init__(self, cfg: Dict[str, Any], device: str) -> None:
        self.cfg, self.device = cfg, device

    def load(self) -> Dict[str, Any]:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        from robot.tools.lerobot_cli import LeRobot
        lr = LeRobot(self.cfg)
        path = str(lr.find_policy())
        before = _mem()
        pcfg = PreTrainedConfig.from_pretrained(path)
        pcfg.device = self.device
        self.policy = get_policy_class(pcfg.type).from_pretrained(path, config=pcfg).to(self.device).eval()
        self.pre, _ = make_pre_post_processors(pcfg, pretrained_path=path,
                                               preprocessor_overrides={"device_processor": {"device": self.device}})
        ds = LeRobotDataset(lr.repo_id, root=lr.root)
        item = ds[int(ds.meta.episodes[0]["dataset_from_index"]) + 400]
        self.batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in item.items()}
        self.batch["task"] = ["Pick the pill from the top left hole and place it in bin 1."]
        self.run(3)                                  # warm up
        after = _mem()
        return {"path": path, "num_steps": getattr(pcfg, "num_steps", None),
                "chunk_size": getattr(pcfg, "chunk_size", None),
                "torch_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "torch_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
                "nvidia_smi_delta_mib": {g: after.get(g, 0) - before.get(g, 0) for g in after}}

    def run(self, n: int) -> List[float]:
        import torch
        out = []
        for _ in range(n):
            t = time.perf_counter()
            with torch.inference_mode():
                self.policy.reset()
                self.policy.predict_action_chunk(self.pre(dict(self.batch)))
            torch.cuda.synchronize()
            out.append((time.perf_counter() - t) * 1000)
        return out


# ---------------------------------------------------------------- Ollama ----
def ollama_generate(url: str, model: str, prompt: str, images: Optional[List[bytes]] = None,
                    num_predict: int = 120, fmt: Optional[str] = None) -> Dict[str, Any]:
    import base64

    import requests
    body: Dict[str, Any] = {"model": model, "prompt": prompt, "stream": True, "keep_alive": -1,
                            "options": {"temperature": 0, "num_predict": num_predict}}
    if fmt:
        body["format"] = fmt
    if images:
        body["images"] = [base64.b64encode(b).decode("ascii") for b in images]
    t0 = time.perf_counter()
    first, text, final = None, "", {}
    with requests.post(f"{url}/api/generate", json=body, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            if d.get("response") and first is None:
                first = time.perf_counter() - t0
            text += d.get("response", "")
            if d.get("done"):
                final = d
    total = time.perf_counter() - t0
    ev, ed = final.get("eval_count", 0), final.get("eval_duration", 1) / 1e9
    return {"first_token_s": round(first or total, 2), "total_s": round(total, 2),
            "tokens_per_s": round(ev / ed, 1) if ed else None, "load_s": round(final.get("load_duration", 0) / 1e9, 2),
            "text": text[:160]}


def ollama_ps(url: str) -> List[Dict[str, Any]]:
    import requests
    try:
        r = requests.get(f"{url}/api/ps", timeout=5).json().get("models", [])
    except Exception:  # noqa: BLE001
        return []
    return [{"model": m.get("name"), "size_mib": round(m.get("size", 0) / 2**20),
             "vram_mib": round(m.get("size_vram", 0) / 2**20),
             "on_gpu_share": round(m.get("size_vram", 0) / max(1, m.get("size", 1)), 2),
             "context": m.get("context_length")} for m in r]


def ollama_unload(url: str, model: str) -> None:
    import requests
    try:
        requests.post(f"{url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)
    except Exception:  # noqa: BLE001
        pass


def hole_crop() -> Optional[bytes]:
    import cv2
    img = cv2.imread(str(resolve("data/scene_empty.png")))
    if img is None:
        return None
    h, w = img.shape[:2]
    crop = img[max(0, 236 - 40):236 + 40, max(0, 485 - 40):485 + 40]
    crop = cv2.resize(crop, (336, 336))
    return cv2.imencode(".png", crop)[1].tobytes()


# -------------------------------------------------------------- Whisper ----
def make_speech(cfg: Dict[str, Any], text: str):
    """A real spoken sentence (Kokoro TTS) as 16 kHz float32, or None."""
    import numpy as np
    model = resolve(str(cfg["tts"].get("kokoro_model", "")))
    voices = resolve(str(cfg["tts"].get("kokoro_voices", "")))
    if not (model.is_file() and voices.is_file()):
        return None, None
    from kokoro_onnx import Kokoro
    k = Kokoro(str(model), str(voices))
    t0 = time.perf_counter()
    samples, rate = k.create(text, voice=str(cfg["tts"].get("voice", "af_heart")), speed=1.0, lang="en-us")
    tts_s = time.perf_counter() - t0
    idx = np.linspace(0, len(samples) - 1, int(len(samples) * 16000 / rate)).astype(int)
    return samples[idx].astype(np.float32), round(tts_s, 2)


# ------------------------------------------------------------------ main ----
def background(fn: Callable[[], Any], stop: threading.Event) -> threading.Thread:
    def loop() -> None:
        while not stop.is_set():
            try:
                fn()
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


def main_from_config(cfg: Dict[str, Any], skip: List[str]) -> int:
    p = plan(cfg)
    g = p["gpus"]
    rep: Dict[str, Any] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": p, "gpus_idle": gpu_memory()}
    print(f"GPU plan: VLA -> GPU {g['vla']}, Whisper -> GPU {g['whisper']}, LLM -> GPU {g['llm']}, "
          f"VLM -> GPU {g['vlm']}")
    print("Idle:", ", ".join(f"GPU {x['index']} {x['used_mib']} MiB used" for x in rep["gpus_idle"]))

    servers = OllamaServers(cfg)
    vla = whisper = None
    speech = None
    llm_url, vlm_url = p["ollama_urls"]["llm"], p["ollama_urls"]["vlm"]
    llm_model, vlm_model = str(cfg["llm"]["model"]), str(cfg["vlm"]["model"])
    try:
        if "vla" not in skip:
            print("\n[VLA] loading smolVLA ...")
            vla = VLABench(cfg, p["devices"]["vla"])
            rep["vla"] = vla.load()
            lat = vla.run(20)
            rep["vla"].update(latency_ms_median=_med(lat), latency_ms_p90=_p90(lat))
            print(f"  memory: {rep['vla']['nvidia_smi_delta_mib']} MiB (nvidia-smi), "
                  f"{rep['vla']['torch_reserved_mib']} MiB reserved by PyTorch")
            print(f"  one inference (sync, {rep['vla']['num_steps']} flow steps): median "
                  f"{rep['vla']['latency_ms_median']} ms, p90 {rep['vla']['latency_ms_p90']} ms")

        if "llm" not in skip or "vlm" not in skip:
            print("\n[Ollama] starting one server per GPU:", servers.start())
        if "llm" not in skip:
            before = _mem()
            r1 = ollama_generate(llm_url, llm_model, "Say hello in five words.", num_predict=20)
            after = _mem()
            r2 = ollama_generate(llm_url, llm_model, PLAN_PROMPT, num_predict=200, fmt="json")
            r3 = ollama_generate(llm_url, llm_model, "Say hello in five words.", num_predict=20)
            rep["llm"] = {"model": llm_model, "gpu": g["llm"], "cold": r1, "plan": r2, "warm": r3,
                          "nvidia_smi_delta_mib": {k: after.get(k, 0) - before.get(k, 0) for k in after},
                          "ps": ollama_ps(llm_url)}
            print(f"  {llm_model}: load {r1['load_s']} s; warm reply: first word {r3['first_token_s']} s, "
                  f"{r3['tokens_per_s']} tokens/s; plan JSON: {r2['total_s']} s")
            print(f"  ps: {rep['llm']['ps']}")
        if "vlm" not in skip:
            img = hole_crop()
            before = _mem()
            q = 'Is there a pill in the hole? Reply JSON {"pill": true or false, "color": "..."}'
            v1 = ollama_generate(vlm_url, vlm_model, q, images=[img] if img else None, num_predict=40, fmt="json")
            after = _mem()
            v2 = ollama_generate(vlm_url, vlm_model, q, images=[img] if img else None, num_predict=40, fmt="json")
            rep["vlm"] = {"model": vlm_model, "gpu": g["vlm"], "cold": v1, "warm": v2,
                          "nvidia_smi_delta_mib": {k: after.get(k, 0) - before.get(k, 0) for k in after},
                          "ps": ollama_ps(vlm_url)}
            print(f"  {vlm_model}: load {v1['load_s']} s; warm answer {v2['total_s']} s -> {v2['text']!r}")
            print(f"  ps (both models on that server): {rep['vlm']['ps']}")
            rep["gpus_with_ollama"] = gpu_memory()

        if "whisper" not in skip:
            # Phase 4: Whisper runs in its OWN process (robot/senses/ears.py WhisperWorker), as in chat/voice
            speech, tts_s = make_speech(cfg, "Pick all the red pills and put them in bin two, please.")
            rep["tts"] = {"kokoro_cpu_s_for_one_sentence": tts_s}
            from robot.senses.ears import WhisperWorker
            size = str(cfg["stt"].get("model_size", "medium"))
            before = _mem()
            whisper = WhisperWorker(cfg)
            info = whisper.start()
            times, text = [], ""
            if speech is not None:
                for _ in range(4):
                    t = time.perf_counter()
                    text, _ = whisper.transcribe(speech)
                    times.append(time.perf_counter() - t)
            after = _mem()
            rep["whisper"] = {"model": size, "device": info["device"], "gpu": info["gpu"],
                              "own_process": True, "load_s_with_warmup": info["load_s"],
                              "audio_s": round(len(speech) / 16000, 1) if speech is not None else None,
                              "transcribe_s_median": _med(times[1:]), "text": text,
                              "nvidia_smi_delta_mib": {k: after.get(k, 0) - before.get(k, 0) for k in after}}
            print(f"\n[Whisper {size}, own process, {info['device']} GPU {info['gpu']}] load {info['load_s']} s; "
                  f"{rep['whisper']['audio_s']} s of speech -> {rep['whisper']['transcribe_s_median']} s; "
                  f"heard: {text!r}")
            print(f"  memory: {rep['whisper']['nvidia_smi_delta_mib']} MiB (nvidia-smi)")

        if "load" not in skip and vla is not None:
            print("\n[Contention] VLA inference time while other models work:")
            base = vla.run(15)
            rows = {"alone": base}
            stop = threading.Event()
            if "llm" not in skip:
                th = background(lambda: ollama_generate(llm_url, llm_model, PLAN_PROMPT, num_predict=300), stop)
                time.sleep(1.5)
                rows["while LLM writes"] = vla.run(15)
                stop.set()
                th.join(timeout=60)
                stop.clear()
            if whisper is not None and speech is not None:
                th = background(lambda: whisper.transcribe(speech), stop)
                time.sleep(0.5)
                rows["while Whisper listens"] = vla.run(15)
                stop.set()
                th.join(timeout=60)
                stop.clear()
            img = hole_crop()
            if "vlm" not in skip:
                th = background(lambda: ollama_generate(vlm_url, vlm_model, "Describe the picture.",
                                                        images=[img] if img else None, num_predict=150), stop)
                time.sleep(1.5)
                rows["while VLM looks"] = vla.run(15)
                stop.set()
                th.join(timeout=120)
                stop.clear()
            # the worst case of Phase 4: you talk, the robot answers and looks while the arm moves
            ths = []
            if "llm" not in skip:
                ths.append(background(lambda: ollama_generate(llm_url, llm_model, PLAN_PROMPT, num_predict=300),
                                      stop))
            if whisper is not None and speech is not None:
                ths.append(background(lambda: whisper.transcribe(speech), stop))
            if "vlm" not in skip:
                ths.append(background(lambda: ollama_generate(vlm_url, vlm_model, "Describe the picture.",
                                                              images=[img] if img else None, num_predict=150),
                                      stop))
            if len(ths) > 1:
                time.sleep(1.5)
                rows["while ALL of them work"] = vla.run(15)
                stop.set()
                for th in ths:
                    th.join(timeout=120)
            rep["contention"] = {k: {"median_ms": _med(v), "p90_ms": _p90(v)} for k, v in rows.items()}
            for k, v in rep["contention"].items():
                print(f"  {k:<24} median {v['median_ms']} ms   p90 {v['p90_ms']} ms")
        rep["gpus_all_loaded"] = gpu_memory()
        print("\nnvidia-smi with everything loaded:")
        for x in rep["gpus_all_loaded"]:
            print(f"  GPU {x['index']}: {x['used_mib']} / {x['total_mib']} MiB used, {x['util']} % busy")
    finally:
        if whisper is not None:
            whisper.stop()
        for url, model in ((llm_url, llm_model), (vlm_url, vlm_model)):
            if url:
                ollama_unload(url, model)
        servers.stop()
    out = resolve("logs") / f"gpu_report_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved: {out}")
    return 0
