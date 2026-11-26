"""Which model runs on which GPU (config.yaml, section "gpus").

GPU numbers are the ones `nvidia-smi` shows. This program sets
CUDA_DEVICE_ORDER=PCI_BUS_ID so PyTorch uses the same numbering.

  * The VLA (smolVLA) and Whisper run inside this program. Before PyTorch
    starts, CUDA_VISIBLE_DEVICES is set so that only their GPUs are visible:
    e.g. vla=1, whisper=0 -> CUDA_VISIBLE_DEVICES="1,0" -> VLA = "cuda:0",
    Whisper = "cuda:1" inside the program.
  * Ollama (LLM and VLM): one Ollama server per GPU, each started with its own
    CUDA_VISIBLE_DEVICES and its own port. A model can then only load on that
    GPU. Your normal Ollama (port 11434) is not changed.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

IN_PROCESS = ("vla", "whisper")


def _gpu(value: Any) -> Optional[int]:
    """0, 1, "0" -> int.  "cpu", None, "" -> None (no GPU)."""
    if value is None:
        return None
    s = str(value).strip().lower()
    return int(s) if s.isdigit() else None


def plan(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The GPU plan from config.yaml, as plain data (no side effects)."""
    g = dict(cfg.get("gpus") or {})
    wanted = {c: _gpu(g.get(c)) for c in ("vla", "whisper", "llm", "vlm")}
    visible: List[int] = []
    for c in IN_PROCESS:
        if wanted[c] is not None and wanted[c] not in visible:
            visible.append(wanted[c])
    devices = {c: (f"cuda:{visible.index(wanted[c])}" if wanted[c] is not None else "cpu")
               for c in IN_PROCESS}
    ports = {int(k): int(v) for k, v in (g.get("ollama_ports") or {}).items()}
    base = int(g.get("ollama_base_port", 11435))
    urls = {}
    for c in ("llm", "vlm"):
        gpu = wanted[c]
        if gpu is None:
            urls[c] = None
        else:
            urls[c] = f"http://127.0.0.1:{ports.get(gpu, base + gpu)}"
    return {"gpus": wanted, "visible": visible, "devices": devices, "ollama_urls": urls,
            "manage_ollama": bool(g.get("manage_ollama", True))}


def apply_process_env(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Set CUDA_DEVICE_ORDER / CUDA_VISIBLE_DEVICES for THIS program. Call before torch is imported."""
    p = plan(cfg)
    if not (cfg.get("gpus") or {}):
        return p
    if "torch" in sys.modules:
        log.warning("PyTorch was imported before the GPU plan was applied; GPU choice may be ignored.")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if p["visible"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(v) for v in p["visible"])
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return p


def model_url(cfg: Dict[str, Any], which: str) -> str:
    """Base URL of the Ollama server that holds `which` ("llm" or "vlm")."""
    url = plan(cfg)["ollama_urls"].get(which) if cfg.get("gpus") else None
    return url or str(cfg[which].get("base_url") or cfg["llm"].get("base_url") or "http://localhost:11434")


# ------------------------------------------------------------ Ollama servers --
def find_ollama() -> Optional[str]:
    exe = shutil.which("ollama")
    if exe:
        return exe
    guess = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    return str(guess) if guess.is_file() else None


def _alive(url: str, timeout: float = 2.0) -> bool:
    try:
        import requests
        return requests.get(f"{url}/api/version", timeout=timeout).ok
    except Exception:  # noqa: BLE001
        return False


class OllamaServers:
    """Starts one `ollama serve` per GPU that the plan uses (and only stops its own)."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.plan = plan(cfg)
        self.procs: Dict[int, subprocess.Popen] = {}
        self._atexit = False
        self.log_dir = Path(__file__).resolve().parent.parent / "logs"

    def wanted(self) -> Dict[int, str]:
        out: Dict[int, str] = {}
        for c in ("llm", "vlm"):
            gpu, url = self.plan["gpus"][c], self.plan["ollama_urls"][c]
            if gpu is not None and url:
                out[gpu] = url
        return out

    def start(self, wait_s: float = 30.0) -> Dict[int, str]:
        """Start missing servers. Returns {gpu: status}."""
        status: Dict[int, str] = {}
        if not self.plan["manage_ollama"]:
            return {g: "not managed" for g in self.wanted()}
        exe = find_ollama()
        for gpu, url in self.wanted().items():
            if _alive(url):
                status[gpu] = f"already running at {url}"
                continue
            if exe is None:
                status[gpu] = "ollama.exe not found"
                continue
            host = url.split("://", 1)[1]
            env = dict(os.environ)
            # By UUID: Ollama numbers identical cards differently from nvidia-smi (measured on
            # this PC: "0" put the models on nvidia-smi's GPU 1). A UUID is unambiguous.
            uuid = gpu_uuids().get(gpu, str(gpu))
            # OLLAMA_VULKAN=0: this Ollama also uses Vulkan, which ignores CUDA_VISIBLE_DEVICES and
            # sees BOTH cards. It then picked the card with the most free memory: measured 26 Nov,
            # the "GPU 0" server put the LLM on GPU 1 (the VLA's card). CUDA only = the right card.
            env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid,
                        "OLLAMA_VULKAN": "0",
                        "OLLAMA_HOST": host, "OLLAMA_KEEP_ALIVE": "-1",
                        "OLLAMA_MAX_LOADED_MODELS": str(int((self.cfg.get("gpus") or {}).get("ollama_max_models", 2))),
                        "OLLAMA_NUM_PARALLEL": "1"})
            self.log_dir.mkdir(parents=True, exist_ok=True)
            out = open(self.log_dir / f"ollama_gpu{gpu}.log", "ab")
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            self.procs[gpu] = subprocess.Popen([exe, "serve"], env=env, stdout=out, stderr=out,
                                               creationflags=flags)
            if not self._atexit:
                # safety net: a program that ends without calling stop() (an early return, an
                # error) must not leave its servers running with the models on the GPUs
                import atexit
                atexit.register(self.stop)
                self._atexit = True
            t0 = time.time()
            while time.time() - t0 < wait_s and not _alive(url):
                time.sleep(0.3)
            status[gpu] = f"started at {url}" if _alive(url) else f"FAILED to start at {url}"
        return status

    def stop(self) -> None:
        for gpu, p in list(self.procs.items()):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
            self.procs.pop(gpu, None)


# ------------------------------------------------------------- nvidia-smi ----
def gpu_uuids() -> Dict[int, str]:
    """{nvidia-smi index: 'GPU-xxxx'}"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    res = {}
    for line in out.strip().splitlines():
        idx, _, uuid = line.partition(",")
        if idx.strip().isdigit():
            res[int(idx)] = uuid.strip()
    return res


def gpu_memory() -> List[Dict[str, Any]]:
    """[{index, name, used_mib, total_mib, util}] from nvidia-smi, [] if not available."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            rows.append({"index": int(parts[0]), "name": parts[1], "used_mib": int(parts[2]),
                         "total_mib": int(parts[3]), "util": int(parts[4])})
    return rows
