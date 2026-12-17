"""The persistent robot runtime (LeRobot 0.7+): load ONCE, then move many times.

v1 started a new `lerobot-rollout` process for every pick (20-40 s of loading
each time). Here the policy is loaded and the arm connected once, at program
start. Then:

    runtime = VLARuntime(cfg); runtime.load()        # policy + arm + warm-up
    runtime.run_steps([("top left", 1), ("bottom right", 2)])
    runtime.estop()                                  # any time, any thread

How a move works (LeRobot's RolloutController, see docs/source/inference.mdx):
  1. robot.set_target(hole, bin) -> the 6 target numbers   (plugins/so101_target)
  2. controller.set_task("Pick the pill from ...")         (the sentence)
  3. controller.start()                                    (policy runs, RTC thread)
  4. robot/body/arm_phases.py follows the arm: REST -> REACH -> GRASP -> CARRY ->
     RELEASE -> RETURN -> DONE.
  5. Next pill: at "rest" (default) the run segment ends while the arm holds its
     rest pose, the target changes and a new segment starts: fresh policy state,
     NO reload, no trip home. At "release" the target changes while the arm is
     still over the bin (experimental, see config.yaml runtime.switch_point).

Safety, all in config.yaml (runtime section):
  * stall detector (changed after the robot test of 2026-11-24):
      - the arm never left its rest pose for N s -> restart the policy state (no
        reload), up to K times. Only while the arm never went out to the board,
        so a restart can never send it into an already emptied hole.
      - once the arm went out, NO restart with the same target any more:
        standing still for N s, or a pick taking longer than move_limit_s, or not
        finishing the way back -> smooth return home, report it, next pill.
  * watchdog: a hard upper limit per move (default 180 s). Only for safety.
  * emergency stop: estop() from a key press or the word "stop" -> the run
    segment ends at once and the arm HOLDS its position (torque stays on, so
    it does not fall). After an emergency stop or a watchdog the next move is
    refused until go_home() brought the arm back to its start pose.
"""
from __future__ import annotations

import logging
import queue
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from robot.body.arm_phases import JOINTS, PhaseConfig, PhaseTracker
from robot.config import PROJECT_ROOT, resolve

log = logging.getLogger(__name__)
PLUGIN_DIR = PROJECT_ROOT / "plugins" / "so101_target"


# ------------------------------------------------------------------ helpers --
def lerobot_version() -> Tuple[int, ...]:
    try:
        from importlib.metadata import version
        return tuple(int(p) for p in re.findall(r"\d+", version("lerobot"))[:3])
    except Exception:  # noqa: BLE001
        return (0,)


def persistent_available() -> bool:
    """True when the installed LeRobot has the RolloutController (0.7+)."""
    if lerobot_version() < (0, 7):
        return False
    try:
        import lerobot.rollout.controller  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def import_plugin():
    """The so101_target robot plugin (installed, or straight from plugins/)."""
    try:
        import lerobot_robot_so101_target as plugin
    except ImportError:
        if str(PLUGIN_DIR) not in sys.path:
            sys.path.insert(0, str(PLUGIN_DIR))
        import lerobot_robot_so101_target as plugin
    return plugin


def camera_configs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """config.yaml cameras.lerobot (the same text lerobot-record gets) -> LeRobot camera configs."""
    import yaml
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    text = str(cfg["cameras"].get("lerobot") or "").strip()
    spec = yaml.safe_load(text) if text else {}
    out = {}
    for name, c in (spec or {}).items():
        c = dict(c)
        if str(c.pop("type", "opencv")) != "opencv":
            raise ValueError(f"camera {name}: only type opencv is supported here")
        out[name] = OpenCVCameraConfig(**c)
    return out


def policy_label(path: str) -> str:
    """'.../smolvla_intuitive_pills_48_target_trim2/checkpoints/020000/pretrained_model'
    -> 'smolvla_intuitive_pills_48_target_trim2 @ 020000'"""
    parts = Path(str(path)).parts
    if "checkpoints" in parts:
        i = parts.index("checkpoints")
        run = parts[i - 1] if i > 0 else "?"
        step = parts[i + 1] if i + 1 < len(parts) else "?"
        return f"{run} @ {step}"
    return Path(str(path)).name


def training_rename_map(policy_dir: str) -> Dict[str, str]:
    """The camera renaming the model was trained with (train_config.json next to the weights).

    16 Dec 2026: VLA-JEPA was trained with camera1 -> exterior_1_left, camera2 -> exterior_2_left
    (the names its pretrained base expects); without the same map the rollout refuses to start
    ("Visual feature mismatch"). Models trained without a map get {} (nothing changes for them).
    """
    import json

    f = Path(str(policy_dir)) / "train_config.json"
    try:
        rename = json.loads(f.read_text(encoding="utf-8")).get("rename_map") or {}
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in rename.items()} if isinstance(rename, dict) else {}


@dataclass
class MoveResult:
    hole: str
    bin: int
    # done | estop | stalled | stuck | timeout | watchdog | needs_home | error | cancelled (soft stop at rest)
    outcome: str = "unknown"
    seconds: float = 0.0
    first_motion_s: Optional[float] = None   # start -> arm left rest
    restarts: int = 0
    pill_held: Optional[bool] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    note: str = ""
    max_away: float = 0.0
    trace: str = ""

    @property
    def ok(self) -> bool:
        return self.outcome == "done"


class _LogTap(logging.Handler):
    """Keeps LeRobot's 'Rollout: ...' health lines and 'Cadence' summaries."""

    def __init__(self, file: Optional[Path]) -> None:
        super().__init__(level=logging.INFO)
        self.lines: deque = deque(maxlen=400)
        self.file = file

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return
        line = f"{time.strftime('%H:%M:%S')} {record.levelname[0]} {record.name}: {msg}"
        self.lines.append(line)
        if self.file is not None:
            try:
                with open(self.file, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass

    def health(self) -> List[str]:
        return [ln for ln in self.lines if "Rollout:" in ln or "Cadence" in ln or "starv" in ln.lower()]


def parse_health(lines: Sequence[str]) -> Dict[str, Any]:
    """Numbers from LeRobot's 'Rollout: loop 29.7/30 Hz · ... · turnaround 210 ms (worst 260)' lines."""
    hz, turn, worst, starved = [], [], [], 0
    for ln in lines:
        m = re.search(r"loop ([\d.]+)/([\d.]+) Hz", ln)
        if m:
            hz.append(float(m.group(1)))
        m = re.search(r"(?:turnaround|infer) ([\d.]+) ms \(worst ([\d.]+)\)", ln)
        if m:
            turn.append(float(m.group(1)))
            worst.append(float(m.group(2)))
        m = re.search(r"starved (\d+)", ln)
        if m:
            starved += int(m.group(1))
    med = lambda v: sorted(v)[len(v) // 2] if v else None  # noqa: E731
    return {"loop_hz": med(hz), "turnaround_ms": med(turn), "turnaround_worst_ms": max(worst) if worst else None,
            "starved_ticks": starved, "samples": len(hz)}


# ================================================================= runtime ===
class VLARuntime:
    """One policy + one robot connection for the whole session."""

    def __init__(self, cfg: Dict[str, Any], mock: Optional[bool] = None, policy_path: Optional[str] = None,
                 on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None, device: Optional[str] = None,
                 log_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.rc = dict(cfg.get("runtime") or {})
        self.mock = bool(self.rc.get("mock", False)) if mock is None else bool(mock)
        self.policy_path = policy_path
        self.on_event = on_event
        self.device = device
        self.phase_cfg = PhaseConfig.from_dict(cfg["vla"].get("phases"))
        self.holes = list(cfg["scene"]["holes"])
        self.n_bins = int(cfg["scene"]["bins"])
        self.log_dir = log_dir if log_dir is not None else resolve("logs")
        self.ctx = None
        self.strategy = None
        self.controller = None
        self.robot = None
        self._serve_thread: Optional[threading.Thread] = None
        self._parent = threading.Event()
        self._rollout_events: "queue.Queue" = queue.Queue()
        self._lock = threading.Lock()
        self._tracker: Optional[PhaseTracker] = None
        self._estop = threading.Event()
        self._soft_stop = threading.Event()   # pause/cancel: stop only if the arm is still at rest
        # 8 Dec: a hand in the arm's way (robot/body/hand_guard.py). While it is set, a move that is
        # still at rest or reaching for / grasping its pill HOLDS where it is (the policy segment ends,
        # the motors keep their position) and goes on with a fresh policy segment when it is cleared.
        self._hold = threading.Event()
        self.hold_reason = ""
        self.needs_home = False
        self.rest_joints: Optional[List[float]] = None
        self.rest_gripper: Optional[float] = None
        self.loaded = False
        self.timings: Dict[str, float] = {}
        self.state: Dict[str, Any] = {"state": "not loaded", "step": 0, "of": 0, "phase": "", "target": ""}
        self.history: List[MoveResult] = []
        self.tap: Optional[_LogTap] = None
        self._trace: Optional[List[List[Any]]] = None
        self._trace_t0 = 0.0
        self.run_stamp = time.strftime("%Y%m%d_%H%M%S")
        self.policy_used = ""
        self.policy_name = ""
        self.policy_type = ""                 # LeRobot policy type: smolvla, act, diffusion, pi05, ...
        # () -> [(x, y, r)] of the pills lying in the bins (set by the app from the live eyes):
        # only these are hidden from the model, so it still sees the arm over the bins
        self.patch_regions: Optional[Callable[[], List[Tuple[int, int, int]]]] = None
        # (hole) -> discs of every OTHER pill (other holes, on the table): hidden from the policy
        self.patch_others: Optional[Callable[[str], List[Tuple[int, int, int]]]] = None
        self.inference_kind = ""              # rtc | sync (runtime.inference: auto picks by policy type)

    # ------------------------------------------------------------- events --
    def _emit(self, kind: str, **data: Any) -> None:
        data["time"] = time.time()
        if self.on_event is not None:
            try:
                self.on_event(kind, data)
            except Exception:  # noqa: BLE001
                log.exception("on_event failed for %s", kind)

    def _on_rollout_event(self, event, payload=None) -> None:
        self._rollout_events.put((event.value if hasattr(event, "value") else str(event), time.monotonic()))

    # --------------------------------------------------------------- load --
    def _rollout_config(self, task: str):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.inference import RTCInferenceConfig, SyncInferenceConfig
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        from lerobot.rollout import BaseStrategyConfig, RolloutConfig

        plugin = import_plugin()
        from robot.tools.lerobot_cli import LeRobot
        policy = self.policy_path or LeRobot(self.cfg).find_policy()
        if policy is None:
            raise FileNotFoundError("No trained policy found (vla.policy_path in config.yaml).")
        policy = str(resolve(str(policy)))
        self.policy_used = policy
        self.policy_name = policy_label(policy)
        pcfg = PreTrainedConfig.from_pretrained(policy)
        pcfg.pretrained_path = policy
        # general overrides (only where the policy has that setting), then per policy type
        by_type = (self.rc.get("policy_overrides_by_type") or {}).get(str(getattr(pcfg, "type", "")), {}) or {}
        for k, v in {**(self.rc.get("policy_overrides") or {}), **by_type}.items():
            if hasattr(pcfg, k):
                setattr(pcfg, k, v)
                log.info("policy setting %s = %s (config.yaml runtime overrides)", k, v)

        r = self.cfg["robot"]
        # 7 Dec: a model trained with POINT targets (where the pill is) picks from anywhere
        from robot.body.models import target_mode
        self.target_mode = target_mode(policy)
        self.picks_anywhere = self.target_mode == "point"
        extra = {}
        if self.picks_anywhere:
            extra = {"target_mode": "point", "hole_points": self._hole_points()}
        if self.mock:
            rcfg = plugin.SO101TargetMockConfig(id="mock", holes=self.holes, n_bins=self.n_bins, **extra,
                                                frames_file=str(resolve(str(self.rc.get("mock_frames") or "")))
                                                if self.rc.get("mock_frames") and resolve(str(self.rc.get("mock_frames"))).is_file()
                                                else "",
                                                frozen=bool(self.rc.get("mock_frozen", False)))
        else:
            cams = camera_configs(self.cfg)
            rcfg = plugin.SO101TargetConfig(port=str(r["port"]), id=str(r["id"]), cameras=cams,
                                            holes=self.holes, n_bins=self.n_bins, **extra)

        kind = str(self.rc.get("inference", "auto")).lower()
        if kind == "auto":
            # RTC only for policies that support it (flow-matching VLAs); ACT, Diffusion, ... run sync
            from robot.body.models import RTC_TYPES
            kind = "rtc" if str(getattr(pcfg, "type", "")) in RTC_TYPES else "sync"
        self.inference_kind = kind
        self.policy_type = str(getattr(pcfg, "type", ""))
        if kind == "rtc":
            rtc = dict(self.rc.get("rtc") or {})
            inference = RTCInferenceConfig(
                rtc=RTCConfig(execution_horizon=int(rtc.get("execution_horizon", 30)),
                              max_guidance_weight=float(rtc.get("max_guidance_weight", 10.0))),
                queue_threshold=int(self.rc.get("queue_threshold", 30)),
                action_starvation_grace_s=float(self.rc.get("starvation_grace_s", 3.0)))
        else:
            inference = SyncInferenceConfig()

        rename_map = training_rename_map(policy)
        if rename_map:
            log.info("camera names as in training: %s", rename_map)
        saved_argv = sys.argv
        sys.argv = [saved_argv[0]]            # RolloutConfig reads --policy.path from sys.argv
        try:
            return RolloutConfig(robot=rcfg, policy=pcfg, strategy=BaseStrategyConfig(), inference=inference,
                                 rename_map=rename_map,
                                 fps=float(self.rc.get("fps", 30)), duration=0.0, task=task,
                                 play_sounds=False, interactive=False, device=self.device or "cuda",
                                 status_interval_s=float(self.rc.get("health_log_s", 5.0)),
                                 return_to_initial_position=bool(self.rc.get("return_home_on_exit", True)))
        finally:
            sys.argv = saved_argv

    def load(self) -> Dict[str, float]:
        """Load the policy, connect the arm (or the mock), start the controller, warm up."""
        from lerobot.rollout import LinkedEvent, RolloutController, build_rollout_context, create_strategy

        t0 = time.monotonic()
        # 7 Dec: the policy runs in THIS process next to the eyes, the voice and the app (threads).
        # Python lets a waiting thread run only every 5 ms by default; the policy gives the GIL away
        # many times per plan, so one busy thread made an ACT plan take 10 s (offline test), and in
        # the app every plan took 110-125 ms instead of ~25 ms. 1 ms switching: the arm gets its turn.
        sw = float(self.rc.get("gil_switch_ms", 1.0))
        if sw > 0:
            import sys
            sys.setswitchinterval(sw / 1000.0)
        self._parent = threading.Event()
        self._rollout_events = queue.Queue()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.tap = _LogTap(self.log_dir / f"runtime_{time.strftime('%Y%m%d_%H%M%S')}.log")
        lr = logging.getLogger("lerobot")
        lr.setLevel(logging.INFO)
        lr.addHandler(self.tap)
        lr.propagate = False                   # keep the console clean; everything is in the log file

        first_task = self.prompt(self.holes[0], 1)
        rcfg = self._rollout_config(first_task)
        self.ctx = build_rollout_context(rcfg, LinkedEvent(self._parent))
        self.timings["load_policy_and_connect_s"] = round(time.monotonic() - t0, 2)
        half = self._half_precision(rcfg)
        if half:
            self.timings["half_precision"] = half
        try:
            import os

            import torch
            if torch.cuda.is_available() and str(rcfg.device).startswith("cuda"):
                idx = torch.device(rcfg.device).index or 0
                props = torch.cuda.get_device_properties(idx)
                self.timings["vla_gpu"] = (f"{props.name}, CUDA_VISIBLE_DEVICES="
                                           f"{os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}, "
                                           f"PCI bus {getattr(props, 'pci_bus_id', '?')}")
                self.timings["vla_gpu_mem_mib"] = round(torch.cuda.memory_allocated(idx) / 2**20)
        except Exception:  # noqa: BLE001
            pass
        self.robot = self.ctx.hardware.robot_wrapper.inner
        self.robot.clear_target()
        self._setup_bin_patch()
        self.robot.add_listener(self._on_observation)
        init = self.ctx.hardware.initial_position or {}
        if init:
            self.rest_joints = [float(init[f"{j}.pos"]) for j in JOINTS]
        # NOT the gripper of the connect pose: it is read with the torque off and is
        # ~12 on the real arm instead of 2.6 (robot test 2026-11-24). Use the
        # absolute value measured on the recordings.
        self.rest_gripper = self.phase_cfg.rest_gripper

        self.strategy = create_strategy(rcfg.strategy)
        self.strategy.setup(self.ctx)
        self.controller = _make_controller(RolloutController)(self.strategy, self.ctx,
                                                              on_event=self._on_rollout_event)
        self._serve_thread = threading.Thread(target=self.controller.serve, name="rollout-serve", daemon=True)
        self._serve_thread.start()
        if self.rc.get("warmup", True):
            t1 = time.monotonic()
            try:
                self.timings["warmup_inferences_ms"] = self.warmup(int(self.rc.get("warmup_inferences", 2)))
            except RuntimeError:
                self.close()                   # arm home, motors off, GPU memory free
                raise
            self.timings["warmup_s"] = round(time.monotonic() - t1, 2)
        self.timings["total_load_s"] = round(time.monotonic() - t0, 2)
        self.loaded = True
        self.state.update(state="idle")
        self._emit("loaded", timings=dict(self.timings), mock=self.mock)
        return dict(self.timings)

    # Policies whose fp16 actions were compared with bf16 on the same input and noise (17 Dec, GR00T:
    # at most 0.5 deg apart, mean 0.1 deg). Others stay as they are until they are checked the same way.
    HALF_OK = ("groot",)

    def _half_precision(self, rcfg) -> str:
        """vla.runtime.half_precision (auto): a bfloat16 policy runs in float16 on GPUs without fast bf16.

        17 Dec, GR00T N1.7 (3B) on the RTX 2080 Ti (Turing has no bf16 tensor cores): 11 s per plan in
        bf16 (part of the model stayed fp32, 9.6 GB, the card was full) - the arm waited and stalled.
        In fp16: 0.44 s per plan, 6.7 GB. Returns what was done ('' = nothing).
        """
        mode = str(self.rc.get("half_precision", "auto")).lower()
        if mode in ("off", "false", "no", "0"):
            return ""
        try:
            import functools

            import torch
            policy = self.ctx.policy.policy
            pcfg = getattr(policy, "config", None)
            ptype = str(getattr(pcfg, "type", "") or self.policy_type or "").lower()
            if not torch.cuda.is_available() or not str(rcfg.device).startswith("cuda"):
                return ""
            wants_bf16 = getattr(pcfg, "dtype", None) == torch.bfloat16 or bool(getattr(pcfg, "use_bf16", False))
            fast_bf16 = torch.cuda.get_device_capability(torch.device(rcfg.device))[0] >= 8
            if not wants_bf16 or (mode == "auto" and fast_bf16) or ptype not in self.HALF_OK:
                return ""
            inner = getattr(policy, "_groot_model", None)
            (inner if inner is not None else policy).half()
            if hasattr(pcfg, "use_bf16"):
                pcfg.use_bf16 = False                  # its own bf16 autocast off; ours below is fp16
            targets = [policy]
            base = policy.get_base_model() if hasattr(policy, "get_base_model") else None
            if base is not None and base is not policy:
                targets.append(base)
            orig = getattr(base if base is not None else policy, "predict_action_chunk")

            @functools.wraps(orig)                     # the RTC engine inspects the signature
            def predict_fp16(*args, **kwargs):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = orig(*args, **kwargs)
                return out.float() if torch.is_tensor(out) else out

            for t in targets:
                object.__setattr__(t, "predict_action_chunk", predict_fp16)
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            log.info("half precision: %s runs in float16 (GPU without fast bfloat16)", ptype)
            return "float16"
        except Exception:  # noqa: BLE001 - keep the policy as it was
            log.exception("half precision failed; the policy runs unchanged")
            return ""

    def _setup_bin_patch(self) -> None:
        """vla.empty_bins_at_rest: the policy sees EMPTY bins until the arm leaves its rest pose
        (the models learned "pill in a bin = done"; measured 3 Dec, docs/PHASE6_REPORT.md)."""
        self.bin_patch = False
        if not (self.cfg.get("vla") or {}).get("empty_bins_at_rest", True) or not hasattr(self.robot, "set_patch"):
            return
        try:
            import json

            import cv2
            scene = resolve(str((self.cfg.get("perception") or {}).get("scene_file", "data/scene.json")))
            ref = cv2.imread(str(scene.with_name("scene_empty.png")))
            bins = json.loads(scene.read_text(encoding="utf-8")).get("bins", {}) if scene.is_file() else {}
            if ref is None or not bins:
                log.warning("empty_bins_at_rest: no scene_empty.png or bins (setup-scene) - not used")
                return
            grow = float((self.cfg.get("perception") or {}).get("bin_margin", 0.25))
            boxes = []
            for x1, y1, x2, y2 in bins.values():
                lx, hx, ly, hy = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
                mx, my = int((hx - lx) * grow), int((hy - ly) * grow)
                boxes.append([lx - mx, ly - my, hx + mx, hy + my])
            cam = str(self.cfg["cameras"].get("overhead_name", "camera1"))
            self.robot.set_patch(cam, boxes, cv2.cvtColor(ref, cv2.COLOR_BGR2RGB))
            self.bin_patch = True
            log.info("empty_bins_at_rest: on (%s, boxes %s)", cam, boxes)
        except Exception as exc:  # noqa: BLE001
            log.warning("empty_bins_at_rest not used: %s", exc)

    def warmup(self, n: int = 2) -> List[float]:
        """Run the policy n times on a live observation WITHOUT moving the arm, then reset its state.

        The first inference on a GPU is slow (CUDA kernels, memory). Doing it here,
        before the greeting, means the first real move starts at full speed.
        """
        import torch
        from lerobot.policies import prepare_observation_for_inference
        from lerobot.utils.constants import OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame

        ctx = self.ctx
        policy = ctx.policy.policy
        out = []
        obs = ctx.hardware.robot_wrapper.get_observation()
        obs_p = ctx.processors.robot_observation_processor(obs)
        frame = build_dataset_frame(ctx.data.dataset_features, obs_p, prefix=OBS_STR)
        task = self.prompt(self.holes[0], 1)
        device = ctx.runtime.cfg.device
        for _ in range(max(1, n)):
            t = time.perf_counter()
            batch = prepare_observation_for_inference({k: v.copy() for k, v in frame.items()}, device, task,
                                                      self.robot.robot_type)
            batch["task"] = [task]
            try:
                with torch.inference_mode():
                    pre = ctx.policy.preprocessor(batch)
                    if hasattr(policy, "predict_action_chunk"):
                        policy.predict_action_chunk(pre)
                    else:
                        policy.select_action(pre)
            except Exception as exc:  # noqa: BLE001 - some policies need a history (Diffusion): skip
                m = (re.search(r"'([\w.\-\[\]]+)' is required but not installed", str(exc))
                     or re.search(r"No module named '([\w.\-]+)'", str(exc)))
                if m or isinstance(exc, ImportError):
                    # 17 Dec (GR00T, dm-tree): found at the first task, the engine died there. Say it now.
                    raise RuntimeError(f"this model cannot run here: the Python package "
                                       f"'{m.group(1) if m else exc}' is not installed") from exc
                log.info("warm-up inference skipped for %s: %s", self.policy_type or "this policy", exc)
                break
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            out.append(round((time.perf_counter() - t) * 1000, 1))
        policy.reset()
        for p in (ctx.policy.preprocessor, ctx.policy.postprocessor):
            if hasattr(p, "reset"):
                p.reset()
        return out

    def prompt(self, hole: str, bin_: int) -> str:
        if getattr(self, "picks_anywhere", False):
            # point models: WHERE comes from the numbers; the sentence is the same for every pill
            return str(self.cfg["vla"].get("prompt_anywhere", "Pick the pill and place it in bin {bin}.")
                       ).format(bin=int(bin_))
        return str(self.cfg["vla"]["prompt"]).format(hole=hole, bin=int(bin_), color="")

    def _hole_points(self) -> Dict[str, List[float]]:
        import json
        scene = resolve(str((self.cfg.get("perception") or {}).get("scene_file", "data/scene.json")))
        try:
            return {k: [float(v[0]), float(v[1])] for k, v in
                    json.loads(scene.read_text(encoding="utf-8")).get("holes", {}).items()}
        except (OSError, ValueError):
            return {}

    # -------------------------------------------------------- observation --
    def _on_observation(self, obs: Dict[str, Any], now: float) -> None:
        tr = self._tracker
        if tr is None:
            return
        joints = [float(obs[f"{j}.pos"]) for j in JOINTS]
        g = float(obs["gripper.pos"])
        tr.update(joints, g, now)
        if getattr(self, "bin_patch", False) and getattr(self.robot, "_patch_on", False) \
                and tr.phase == "CARRY" and getattr(self, "_patch_mode", "") != "discs" \
                and getattr(self, "_patch_discs_known", False):
            # carrying: the arm comes over the bins - hide only the pills lying there, so the model
            # still sees its own arm
            self._patch_mode = "discs"
            self.robot.show_empty_bins(True, discs_only=True)
        if getattr(self, "bin_patch", False) and getattr(self.robot, "_patch_on", False) \
                and tr.phase in ("RELEASE", "RETURN", "DONE"):
            # the pill is let go: from now on the model sees the real bins (in the recordings the
            # pill was in the bin from here on). Before this, pills in the bins made the model
            # think "done": 3 Dec it turned back 1.9 s into the reach with 3 pills in the bins.
            self.robot.show_empty_bins(False)
        if getattr(self.robot, "_others_on", False) and tr.phase == "DONE":
            self.robot.show_others(False)
        trace = self._trace
        if trace is not None and len(trace) < 30 * 600:
            act = getattr(self.robot, "last_action", None) or {}
            trace.append([round(now - self._trace_t0, 3), *[round(j, 2) for j in joints], round(g, 2),
                          *[round(float(act.get(f"{j}.pos", float("nan"))), 2) for j in JOINTS + ["gripper"]],
                          tr.phase, round(tr.last_away, 1)])

    def _save_trace(self, step: int, hole: str, bin_: int) -> Optional[Path]:
        """30 Hz record of one move (joints, gripper, commanded action, phase) for later tuning."""
        trace, self._trace = self._trace, None
        if not trace or not self.rc.get("trace", True):
            return None
        try:
            import csv
            # one runtime = many moves: number them, or a second "top right -> bin 2"
            # overwrites the first one's trace
            self._trace_n = getattr(self, "_trace_n", 0) + 1
            f = self.log_dir / (f"trace_{self.run_stamp}_move{self._trace_n:02d}_step{step}_"
                                f"{hole.replace(' ', '_')}_bin{bin_}.csv")
            with open(f, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["t", *JOINTS, "gripper", *[f"cmd_{j}" for j in JOINTS + ["gripper"]], "phase", "away"])
                w.writerows(trace)
            return f
        except Exception:  # noqa: BLE001
            log.exception("could not save the trace")
            return None

    # ------------------------------------------------------ segment control --
    def _wait(self, cond: Callable[[], bool], timeout: float) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if cond():
                return True
            time.sleep(0.01)
        return cond()

    def _start_segment(self) -> bool:
        if self.controller.running:
            return True
        if not self.controller.start():
            return False
        return self._wait(lambda: self.controller.running, 5.0)

    def _end_segment(self, timeout: float = 5.0) -> bool:
        if not self.controller.running:
            return True
        self.controller.end_segment()
        return self._wait(lambda: not self.controller.running, timeout)

    def _missing_package(self) -> str:
        """The name of a Python package the policy said it needs but cannot import, else ''."""
        lines = list(self.tap.lines) if self.tap is not None else []
        tb = getattr(self.controller, "failure_traceback", "") or "" if self.controller is not None else ""
        for ln in lines[-40:] + tb.splitlines()[-5:]:
            m = (re.search(r"'([\w.\-\[\]]+)' is required but not installed", ln)
                 or re.search(r"No module named '([\w.\-]+)'", ln))
            if m:
                return m.group(1)
        return ""

    def _check_engine(self) -> Optional[str]:
        if self.controller is not None and self.controller.failed:
            tb = self.controller.failure_traceback or ""
            return tb.strip().splitlines()[-1] if tb else "inference engine failed"
        if self.controller is not None and self.controller.stopped:
            return "controller stopped"
        return None

    # -------------------------------------------------------------- moves --
    def move(self, hole: str, bin_: int) -> MoveResult:
        return self.run_steps([(hole, bin_)])[0]

    def run_steps(self, steps: Sequence[Tuple[str, int]], switch_point: Optional[str] = None,
                  on_step: Optional[Callable[[int, MoveResult], None]] = None) -> List[MoveResult]:
        """Pick-and-place one pill after the other WITHOUT reloading anything."""
        if not self.loaded:
            raise RuntimeError("runtime not loaded")
        switch = str(switch_point or self.rc.get("switch_point", "rest")).lower()
        self._soft_stop.clear()              # a pause asked for between moves is handled by the caller
        results: List[MoveResult] = []
        steps = [(str(h), int(b)) for h, b in steps]
        n = len(steps)
        recovered = False
        for i, (hole, bin_) in enumerate(steps):
            nxt = steps[i + 1] if i + 1 < n else None
            res = self._one_move(hole, bin_, i, n, switch=switch, has_next=nxt is not None)
            missing = self._missing_package() if res.outcome == "error" else ""
            if missing:
                # 17 Dec (GR00T): a reload cannot install a package - it only loaded the model a second
                # time, ran out of GPU memory and left the cameras off. Say what is missing instead.
                res.note = f"this model needs the Python package '{missing}', which is not installed"
                recovered = True
            if res.outcome == "error" and self.rc.get("auto_recover", True) and not recovered \
                    and self._check_engine():
                # Last resort: the inference engine died (e.g. ran out of actions). Reload once.
                recovered = True
                self._emit("recover", step=i + 1, reason=res.note)
                if self.recover():
                    res = self._one_move(hole, bin_, i, n, switch=switch, has_next=nxt is not None)
                    res.note = (res.note + "; " if res.note else "") + "after one automatic reload"
            results.append(res)
            self.history.append(res)
            if on_step:
                on_step(i, res)
            if res.outcome == "cancelled":
                break
            if res.outcome in ("done", "switched"):
                continue
            # A failed pick that ended safely at home: say so and go on with the next pill.
            if (res.outcome in ("stalled", "stuck", "timeout", "missed") and not self.needs_home
                    and not self._estop.is_set() and self.rc.get("continue_after_failed_step", True)):
                continue
            break
        self._end_segment()
        self._tracker = None
        self._soft_stop.clear()
        if self._estop.is_set():
            self.state.update(state="estop")
        elif self.needs_home:
            self.state.update(state="needs_home")
        else:
            self.state.update(state="idle", phase="", target="")
        return results

    def _one_move(self, hole: str, bin_: int, i: int, n: int, switch: str, has_next: bool) -> MoveResult:
        rc = self.rc
        res = MoveResult(hole=hole, bin=bin_)
        if self._estop.is_set() or self.needs_home:
            res.outcome, res.note = "needs_home", "emergency stop or watchdog earlier: go home first"
            return res
        problem = self._check_engine()
        if problem:
            res.outcome, res.note = "error", problem
            return res
        stall_leave = float(rc.get("stall_leave_s", 20))
        retries = int(rc.get("stall_retries", 2))
        still_s = float(rc.get("stall_still_s", 15))
        return_limit = float(rc.get("return_limit_s", 25))
        move_limit = float(rc.get("move_limit_s", 90))
        watchdog = float(rc.get("watchdog_s", 180))

        continuing = self._tracker is not None and switch == "release" and self.controller.running
        tracker = PhaseTracker(self.phase_cfg, rest_joints=self.rest_joints, rest_gripper=self.rest_gripper)
        if continuing:
            tracker.need_close_first = True       # the gripper is still open from the release
            tracker.came_home_done = False
        self.robot.set_target(hole, bin_)
        self.controller.set_task(self.prompt(hole, bin_))
        with self._lock:
            self._trace_t0 = time.monotonic()
            self._trace = [] if rc.get("trace", True) else None
            self._tracker = tracker
        if getattr(self, "bin_patch", False) and not continuing:
            regions = None
            if self.patch_regions is not None:
                try:
                    regions = self.patch_regions()    # the pills in the bins now (live eyes)
                except Exception:  # noqa: BLE001
                    log.exception("patch regions failed")
            if hasattr(self.robot, "set_patch_discs"):
                self.robot.set_patch_discs(regions)  # None = keep the whole bin boxes also while carrying
            self._patch_discs_known = regions is not None
            self._patch_mode = "boxes"
            # rest, reach, grasp: the whole bins look empty (the arm is far from them); measured 3 Dec:
            # ACT turned back mid-reach in 10 of 16 recorded frames with a pill in a bin, 0 of 16 hidden
            self.robot.show_empty_bins(True)
        if getattr(self, "bin_patch", False) and hasattr(self.robot, "set_patch_others"):
            others = []
            if self.patch_others is not None and (self.cfg.get("vla") or {}).get("only_target_visible", True):
                try:
                    others = self.patch_others(hole)   # the other pills: the model sees only its target
                except Exception:  # noqa: BLE001
                    log.exception("patch others failed")
            self.robot.set_patch_others(others)
            self.robot.show_others(bool(others))
        self.state.update(state="moving", step=i + 1, of=n, phase=tracker.phase, target=f"{hole} -> bin {bin_}")
        t0 = time.monotonic()
        if not continuing and not self._start_segment():
            res.outcome, res.note = "error", self._check_engine() or "could not start the policy"
            return res
        self._emit("move_started", step=i + 1, of=n, hole=hole, bin=bin_, continuing=continuing)
        seg_start, seen = t0, 0
        unjams = 0

        def give_up(outcome: str, note: str) -> None:
            """The arm went out but does not finish: smooth return home, never the same target again."""
            self._emit(outcome, step=i + 1, phase=tracker.phase, note=note)
            ok = self._home_inline()
            res.outcome = outcome if ok else "needs_home"
            res.note = note + ("" if ok else "; the trip home failed")
            self.needs_home = not ok

        while True:
            time.sleep(0.02)
            now = time.monotonic()
            if len(tracker.events) > seen:
                for ev in tracker.events[seen:]:
                    self.state["phase"] = ev.phase
                    if ev.phase == "REACH" and res.first_motion_s is None:
                        res.first_motion_s = round(now - t0, 2)
                    self._emit("phase", step=i + 1, phase=ev.phase, t=ev.t, gripper=ev.gripper)
                seen = len(tracker.events)
            if self._estop.is_set():
                self._end_segment()
                res.outcome = "estop"
                self.needs_home = tracker.left_rest and not tracker.done
                break
            if (self._hold.is_set() and not tracker.done
                    and not (self._soft_stop.is_set() and not tracker.left_rest)
                    and tracker.phase in tuple(self.rc.get("hold_phases", ("REST", "REACH", "GRASP")))):
                held = self._hold_here(i, tracker)
                t0 += held
                seg_start += held
                if tracker.left_rest_at is not None:
                    tracker.left_rest_at += held
                continue
            if self._soft_stop.is_set() and not tracker.left_rest:
                # pause / cancel before the arm left its rest pose: end the policy, nothing happened
                self._end_segment()
                res.outcome, res.note = "cancelled", "stopped at rest before the pick (pause or cancel)"
                break
            problem = self._check_engine()
            if problem:
                res.outcome, res.note = "error", problem
                self.needs_home = tracker.left_rest and not tracker.done
                break
            if tracker.done and tracker.last_away > self.phase_cfg.back:
                # home within home_loose: drive the last degrees to the exact rest pose (3 s), so the
                # next pick starts where every recording started
                self._emit("finish_home", step=i + 1, phase=tracker.phase)
                self._end_segment()
                if not self._home_inline():
                    res.outcome, res.note = "needs_home", "the last bit home failed"
                    self.needs_home = True
                    break
            if tracker.done:
                res.outcome = "done"
                if tracker.release_missing and tracker.pill_held() is False:
                    # robot test 2 Dec (bottom right): the gripper opened only half, closed on
                    # nothing and the arm came straight home. Not a finished pick.
                    res.outcome = "missed"
                    res.note = "came home with an empty gripper and without a release (missed grasp)"
                elif tracker.grasp_missing:
                    # NOT a miss: on the real arm the gripper phases can be missed on a good pick
                    # (robot test 2026-11-24). The camera check in robot/body/hands.py decides.
                    res.note = ("came back home, but no grasp was seen on the gripper (pill maybe not taken)"
                                + (f"; {tracker.regrasps} empty grasp(s)" if tracker.regrasps else ""))
                elif tracker.regrasps:
                    res.note = f"{tracker.regrasps} empty grasp(s) before it held the pill"
                if not (has_next and switch == "release"):
                    self._end_segment()          # hold at rest; next move starts a fresh segment
                break
            if has_next and switch == "release" and tracker.reached("RELEASE"):
                res.outcome = "switched"
                break
            if now - t0 > watchdog:
                self._end_segment()
                res.outcome, res.note = "watchdog", f"no finish after {watchdog:.0f} s"
                self.needs_home = tracker.left_rest
                self._emit("watchdog", step=i + 1, seconds=round(now - t0, 1))
                break
            away = tracker.last_away
            if tracker.phase in ("RELEASE", "RETURN") and (
                    tracker.seconds_in_phase(now) > return_limit
                    or (tracker.last_away > self.phase_cfg.back and tracker.still_for(now) > still_s)):
                # The pill is already let go. Restarting the policy with the same target could
                # send the arm into the now empty hole again. Bring it home smoothly instead.
                self._emit("finish_home", step=i + 1, phase=tracker.phase)
                ok = self._home_inline()
                res.outcome = "done" if ok else "needs_home"
                res.note = "back home by smooth return (the policy did not finish the way back)"
                self.needs_home = not ok
                break
            if tracker.went_far:
                if (tracker.phase == "CARRY" and tracker.pill_held() and unjams < 2
                        and tracker.still_for(now) > min(still_s, 3.0)):
                    # holding the pill but not moving (pressed into the hole, 7 Dec): going home now
                    # would drop it on the table. Restart the policy in place: a fresh plan from here.
                    unjams += 1
                    self._emit("unjam", step=i + 1, phase=tracker.phase, n=unjams)
                    self._end_segment()
                    self._start_segment()
                    tracker.last_motion = now
                    continue
                if away > self.phase_cfg.back and tracker.still_for(now) > still_s:
                    give_up("stuck", f"arm stood still for {still_s:.0f} s away from rest "
                                     f"(phase {tracker.phase})")
                    break
                if tracker.left_rest_at is not None and now - tracker.left_rest_at > move_limit:
                    give_up("timeout", f"pick not finished {move_limit:.0f} s after leaving rest "
                                       f"(phase {tracker.phase})")
                    break
                continue
            # The arm never went out to the board: a restart cannot hit an emptied hole.
            if away > self.phase_cfg.leave:
                if tracker.still_for(now) > still_s:
                    give_up("stuck", f"arm stood still for {still_s:.0f} s near rest")
                    break
                continue
            if now - max(seg_start, now - tracker.at_rest_for(now)) <= stall_leave:
                continue
            if res.restarts >= retries:
                self._end_segment()
                res.outcome = "stalled"
                res.note = f"did not start after {res.restarts} restarts"
                self.needs_home = False
                self._emit("stalled", step=i + 1, phase=tracker.phase, restarts=res.restarts)
                break
            res.restarts += 1
            self._emit("restart", step=i + 1, phase=tracker.phase, restart=res.restarts)
            self._end_segment()
            self._start_segment()            # fresh policy state, same target, no reload
            seg_start = time.monotonic()
        res.seconds = round(time.monotonic() - t0, 2)
        res.pill_held = tracker.pill_held()
        res.events = [e.__dict__ for e in tracker.events]
        res.max_away = round(tracker.max_away, 1)
        tf = self._save_trace(i + 1, hole, bin_)
        res.trace = str(tf) if tf else ""
        self._emit("move_done", step=i + 1, of=n, hole=hole, bin=bin_, outcome=res.outcome,
                   seconds=res.seconds, pill_held=res.pill_held, restarts=res.restarts)
        return res

    # ------------------------------------------------------------- safety --
    def hold(self, on: bool, reason: str = "") -> None:
        """Hold the arm where it is (on) / let it go on (off). Any thread; see _hold_here."""
        if on:
            self.hold_reason = reason or "hold"
            self._hold.set()
        else:
            self._hold.clear()

    def _hold_here(self, i: int, tracker: Any) -> float:
        """End the policy segment (the arm holds its position), wait until the hold is cleared (or an
        emergency stop), then start a fresh segment from here - the same way the stall restart does.
        Returns the seconds held (the move's timers do not count them)."""
        t0 = time.monotonic()
        self._emit("hold", step=i + 1, phase=tracker.phase, reason=self.hold_reason)
        self.state["held"] = self.hold_reason
        self._end_segment()
        def cancelled() -> bool:              # pause / cancel while it still rests: end the move instead
            return self._soft_stop.is_set() and not tracker.left_rest
        while self._hold.is_set() and not self._estop.is_set() and not cancelled():
            time.sleep(0.05)
        self.state.pop("held", None)
        held = time.monotonic() - t0
        if not self._estop.is_set() and not cancelled():
            self._emit("hold_end", step=i + 1, phase=tracker.phase, seconds=round(held, 1))
            self._start_segment()
            tracker.last_motion = time.monotonic()
        return held

    def request_soft_stop(self) -> None:
        """Pause/cancel: if the arm has not left its rest pose yet, end this move now ('cancelled').
        Once it is out, the pick is finished normally (a pill must not hang in the air)."""
        self._soft_stop.set()

    def estop(self, reason: str = "") -> None:
        """Stop the arm NOW (it holds its position). Callable from any thread."""
        self._estop.set()
        if self.controller is not None:
            self.controller.end_segment()
        self.state.update(state="estop")
        self._emit("estop", reason=reason)

    def _home_inline(self, timeout: float = 15.0) -> bool:
        """Smooth 3 s return to the start pose; keeps the emergency-stop state as it is."""
        estop = self._estop.is_set()
        ok = self.go_home(timeout)
        if estop:
            self._estop.set()
        return ok

    def go_home(self, timeout: float = 15.0) -> bool:
        """Move back to the start pose (slowly, 3 s) and clear the emergency stop."""
        if self.controller is None:
            return False
        self._end_segment()
        while not self._rollout_events.empty():
            self._rollout_events.get_nowait()
        self.controller.reset()
        ok = False
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                ev, _ = self._rollout_events.get(timeout=0.2)
            except queue.Empty:
                continue
            if ev in ("reset_done", "reset_skipped"):
                ok = True
                break
            if ev == "reset_failed":
                break
        if ok:
            self._estop.clear()
            self.needs_home = False
            self.state.update(state="idle", phase="", target="")
        self._emit("home", ok=ok)
        return ok

    def recover(self) -> bool:
        """Rebuild after an inference-engine failure: close (slow return home), load again."""
        self.reloads = getattr(self, "reloads", 0) + 1
        try:
            self.close()
        except Exception:  # noqa: BLE001
            log.exception("close during recover failed")
        self.needs_home = False
        self._estop.clear()
        try:
            self.load()
            return True
        except Exception as exc:  # noqa: BLE001
            log.exception("reload failed")
            self.state.update(state="failed", note=str(exc))
            return False

    def status(self) -> Dict[str, Any]:
        tr = self._tracker
        out = dict(self.state)
        if tr is not None:
            out.update(phase=tr.phase, away=round(tr.last_away, 1), gripper=round(tr.last_gripper, 1))
        return out

    def health(self) -> Dict[str, Any]:
        return parse_health(self.tap.health() if self.tap else [])

    def close(self) -> None:
        """Stop the controller, go home (if configured) and disconnect."""
        if self.controller is not None:
            try:
                self._end_segment()
                self.controller.stop()
                if self._serve_thread is not None:
                    self._serve_thread.join(timeout=10)
            finally:
                try:
                    self.strategy.teardown(self.ctx)
                finally:
                    self._parent.set()
        if self.tap is not None:
            logging.getLogger("lerobot").removeHandler(self.tap)
        self.loaded = False
        self.state.update(state="closed")
        # 17 Dec: give the policy's GPU memory back. Before, recover() loaded GR00T (3B) a second time
        # next to the old copy that was still referenced here: out of memory on the 11 GB card.
        self.controller = self.strategy = self.ctx = self.robot = None
        self._serve_thread = None
        try:
            import gc

            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


class PersistentArm:
    """The agent's arm (same interface as v1's lerobot_cli.Arm), backed by ONE loaded runtime."""

    def __init__(self, cfg: Dict[str, Any], runtime: VLARuntime) -> None:
        self.cfg = cfg
        self.runtime = runtime
        self.last: Optional[MoveResult] = None

    @property
    def picks_anywhere(self) -> bool:
        """The model was trained with point targets: it can pick pills outside the holes too."""
        return bool(getattr(self.runtime, "picks_anywhere", False))

    def prompt(self, color: Optional[str], hole: str, bin_: int) -> str:
        return str(self.cfg["vla"]["prompt"]).format(color=color or "", hole=hole, bin=bin_)

    def ready(self) -> Optional[str]:
        """None if the arm can be used, else a spoken reason."""
        st = self.runtime.state.get("state")
        if not self.runtime.loaded:
            return "My arm is not ready yet."
        if st == "estop":
            return "The emergency stop is active. Tell me to go home first."
        if self.runtime.needs_home:
            return "My arm stopped away from its rest pose. Tell me to go home first."
        return None

    def move(self, color: Optional[str], hole: str, bin_: int) -> int:
        self.last = self.runtime.move(hole, int(bin_))
        return 0 if self.last.ok else 1

    # Phase 4: the hands (robot/body/hands.py) call these from other threads
    def estop(self, reason: str = "") -> None:
        self.runtime.estop(reason)

    def soft_stop(self) -> None:
        self.runtime.request_soft_stop()

    def hold(self, on: bool, reason: str = "") -> None:
        self.runtime.hold(on, reason)

    def go_home(self) -> bool:
        return self.runtime.go_home()

    def busy(self) -> bool:
        return self.runtime.state.get("state") == "moving"

    def status(self) -> Dict[str, Any]:
        return self.runtime.status()


def _make_controller(base):
    """RolloutController + end_segment(): stop the policy but HOLD the pose (no trip home).

    LeRobot's reset() always drives the arm back to its start pose. For a stall
    restart, an emergency stop and the switch between two pills we only want to
    end the run segment; the segment end then holds the last commanded pose.
    This mirrors RolloutController.reset() without the reset request.
    """
    class ArmController(base):
        def end_segment(self) -> bool:
            with self._control_lock:
                if self._stopped.is_set() or self._stop_requested.is_set():
                    return False
                self._start_requested.clear()
                self._ctx.policy.inference.stop_autosteer()
                self._ctx.policy.inference.pause()
                self._segment_stop.set()
                self._wake.set()
                return True
    return ArmController
