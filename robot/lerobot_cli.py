"""Build and run the LeRobot commands: record, train, and run the trained VLA.

We call the installed LeRobot programs (lerobot-record, lerobot-train,
lerobot-rollout) instead of importing LeRobot's Python internals. The command
line changes far less between LeRobot versions than the internal code does.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from robot.config import PROJECT_ROOT, resolve

_HELP_CACHE: Dict[str, Optional[str]] = {}


def help_text(exe: str, type_flags: Optional[List[str]] = None, timeout_s: int = 240) -> Optional[str]:
    """The --help text of a program (plain + with the type flags), or None."""
    key = exe + "|" + " ".join(type_flags or [])
    if key in _HELP_CACHE:
        return _HELP_CACHE[key]
    path = shutil.which(exe) or exe
    text = ""
    for extra in ([], type_flags or []):
        try:
            out = subprocess.run([path] + extra + ["--help"], capture_output=True, text=True,
                                 timeout=timeout_s, errors="replace")
        except (FileNotFoundError, OSError):
            _HELP_CACHE[key] = None
            return None
        except subprocess.TimeoutExpired:
            continue
        text += (out.stdout or "") + (out.stderr or "")
    _HELP_CACHE[key] = text if text.strip() else None
    return _HELP_CACHE[key]


def _known(text: Optional[str], flag: str) -> bool:
    return bool(text) and bool(re.search(re.escape(flag) + r"(?![\w.])", text))


def _policy_type(cmd: List[str]) -> Optional[str]:
    """The policy type ('smolvla', 'act', ...) of a --policy.path=<folder> in the command."""
    for a in cmd[1:]:
        if a.startswith("--policy.path="):
            cfg_file = resolve(a.split("=", 1)[1]) / "config.json"
            try:
                return str(json.loads(cfg_file.read_text(encoding="utf-8")).get("type") or "") or None
            except (OSError, ValueError):
                return None
    return None


def unknown_flags(cmd: List[str]) -> Optional[List[str]]:
    """Flags of this command the installed program does not list. None = cannot start."""
    types = [a for a in cmd[1:] if re.match(r"--(robot|teleop|strategy|policy)\.type=", a)]
    ptype = _policy_type(cmd)
    if ptype and not any(t.startswith("--policy.type=") for t in types):
        types.append(f"--policy.type={ptype}")      # --help then lists the policy's options
    text = help_text(cmd[0], types)
    if text is None:
        return None
    return [f for f in (a.split("=", 1)[0] for a in cmd[1:] if a.startswith("--"))
            if f != "--policy.path" and not _known(text, f)]


def compat_args(exe: str, args: List[str]) -> List[str]:
    """Adapt options to the installed LeRobot version.

    LeRobot 0.7 replaced Weights & Biases (--wandb.*) with trackio (--trackio.*).
    Only translated when the installed program knows --trackio.enable and not
    --wandb.enable, so the old env (LeRobot 0.6.2) keeps exactly the v1 command.
    """
    if not any(a.startswith("--wandb.") for a in args):
        return list(args)
    text = help_text(exe)
    if not (_known(text, "--trackio.enable") and not _known(text, "--wandb.enable")):
        return list(args)
    out = []
    for a in args:
        if a.startswith("--wandb."):
            key, _, val = a.partition("=")
            new = "--trackio." + key[len("--wandb."):]
            if not _known(text, new):
                continue                            # no trackio equivalent: drop it
            a = f"{new}={val}" if val else new
        out.append(a)
    return out


def run(cmd: List[str]) -> int:
    exe = shutil.which(cmd[0]) or cmd[0]
    try:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([exe] + cmd[1:], env=env).returncode
    except FileNotFoundError:
        print(f"[ERROR] Could not start '{cmd[0]}'. Activate the conda env that has LeRobot "
              "(conda activate robot_v2; v1: gpu) or put the full path in config.yaml (lerobot section).")
        return 127
    except KeyboardInterrupt:
        print("\n[stopped by Ctrl+C]")
        return 130


def show(cmd: List[str]) -> str:
    """The command as one line you could paste into a terminal."""
    return " ".join(f'"{a}"' if (" " in a or "{" in a) else a for a in cmd)


class LeRobot:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.exe = cfg["lerobot"]
        self.ds = cfg["dataset"]
        self.tr = cfg["training"]
        self.root = resolve(str(self.ds.get("dir", "datasets"))) / str(self.ds["name"])
        self.repo_id = f"{self.ds.get('repo_prefix', 'local')}/{self.ds['name']}"
        self.job = f"{self.tr.get('policy', 'smolvla')}_{self.ds['name']}"
        self.out_dir = resolve(str(self.tr.get("output_dir", "outputs/train"))) / self.job

    # ------------------------------------------------------------ pieces ---
    def _robot(self, with_cameras: bool = True) -> List[str]:
        r = self.cfg["robot"]
        args = [f"--robot.type={r['type']}", f"--robot.port={r['port']}", f"--robot.id={r['id']}"]
        cams = str(self.cfg["cameras"].get("lerobot") or "").strip()
        if with_cameras and cams:
            args.append(f"--robot.cameras={cams}")
        return args

    def _optional(self, exe: str, flags: List[str], types: Optional[List[str]] = None) -> List[str]:
        """Nice-to-have flags: only added when this LeRobot version knows them."""
        text = help_text(exe, types)
        return [f for f in flags if _known(text, f.split("=", 1)[0])]

    # ------------------------------------------------------------ record ---
    def total_episodes(self) -> int:
        info = self.root / "meta" / "info.json"
        if not info.exists():
            return 0
        try:
            return int(json.loads(info.read_text(encoding="utf-8")).get("total_episodes", 0))
        except (ValueError, OSError):
            return 0

    def record_cmd(self, task: str, resume: Optional[bool] = None) -> List[str]:
        t = self.cfg["teleop"]
        exe = str(self.exe.get("record_executable", "lerobot-record"))
        resume = self.total_episodes() > 0 if resume is None else resume
        cmd = [exe] + self._robot() + [
            f"--teleop.type={t['type']}", f"--teleop.port={t['port']}", f"--teleop.id={t['id']}",
            f"--display_data={str(bool(self.ds.get('display_data', False))).lower()}",
            f"--dataset.repo_id={self.repo_id}", f"--dataset.root={self.root}",
            "--dataset.num_episodes=1",
            f"--dataset.episode_time_s={self.ds.get('episode_time_s', 30)}",
            f"--dataset.reset_time_s={self.ds.get('reset_time_s', 1)}",
            "--dataset.push_to_hub=false",
            f"--dataset.single_task={task}",
        ]
        cmd += self._optional(exe, ["--dataset.no_stamp=true", "--play_sounds=false"])
        if resume:
            cmd.append("--resume=true")
        return cmd

    def record(self, task: str) -> bool:
        """Record ONE episode. True if the dataset really grew by one episode."""
        before = self.total_episodes()
        if before == 0 and self.root.exists():
            # A broken first attempt left a folder behind. LeRobot refuses to reuse it.
            target = self.root.parent / "_old" / f"{self.root.name}_{time.strftime('%Y%m%d_%H%M%S')}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(self.root), str(target))
            print(f"  (unfinished folder moved to {target})")
        self.root.parent.mkdir(parents=True, exist_ok=True)
        run(self.record_cmd(task, resume=before > 0))
        return self.total_episodes() == before + 1

    # ------------------------------------------------------------- train ---
    def train_cmd(self, resume: bool = False, episodes: Optional[List[int]] = None) -> List[str]:
        exe = str(self.exe.get("train_executable", "lerobot-train"))
        if resume:
            cfg_file = self._last_checkpoint(self.out_dir)
            if cfg_file is None:
                raise FileNotFoundError(f"No checkpoint to resume from in {self.out_dir}")
            return [exe, f"--config_path={cfg_file / 'train_config.json'}", "--resume=true"]
        name = str(self.tr.get("policy", "smolvla"))
        policies = self.tr.get("policies") or {}
        if name not in policies:
            raise ValueError(f"training.policy '{name}' is not listed under training.policies")
        cmd = [exe] + [str(a).replace("{project}", str(PROJECT_ROOT).replace("\\", "/"))
               for a in policies[name].get("args", [])] + [
            f"--dataset.repo_id={self.repo_id}", f"--dataset.root={self.root}",
            f"--output_dir={self.out_dir}", f"--job_name={self.job}",
            f"--policy.device={self.tr.get('device', 'cuda')}",
            "--policy.push_to_hub=false",
            f"--batch_size={self.tr.get('batch_size', 16)}",
            f"--steps={self.tr.get('steps', 20000)}",
            f"--save_freq={self.tr.get('save_freq', 5000)}",
        ]
        if episodes:
            cmd.append(f"--dataset.episodes={json.dumps(episodes)}")
        rename = str(self.tr.get("rename_map") or "").strip()
        if rename:
            cmd.append(f"--rename_map={rename}")
        return compat_args(exe, cmd + [str(a) for a in (self.tr.get("extra_args") or [])])

    @staticmethod
    def _last_checkpoint(out_dir: Path) -> Optional[Path]:
        """Newest <out_dir>/checkpoints/<step>/pretrained_model folder."""
        ckpts = out_dir / "checkpoints"
        if not ckpts.is_dir():
            return None
        best, best_step = None, -1
        for d in ckpts.iterdir():
            model = d / "pretrained_model"
            if not (model / "config.json").exists():
                continue
            step = int(d.name) if d.name.isdigit() else -1
            if d.name == "last" and best is None:
                best = model
            if step > best_step:
                best, best_step = model, step
        return best

    def find_policy(self) -> Optional[Path]:
        manual = str(self.cfg["vla"].get("policy_path") or "").strip()
        if manual:
            p = resolve(manual)
            return p if p.exists() else None
        return self._last_checkpoint(self.out_dir)

    # ----------------------------------------------------------- rollout ---
    def rollout_args(self, task: str, policy: Optional[Path] = None) -> List[str]:
        """The options for lerobot-rollout (without the program name)."""
        exe = str(self.exe.get("rollout_executable", "lerobot-rollout"))
        policy = policy or self.find_policy()
        if policy is None:
            raise FileNotFoundError(
                "No trained policy found. Train first (python main.py train) or set "
                "vla.policy_path in config.yaml.")
        v = self.cfg["vla"]
        args = ["--strategy.type=base", f"--policy.path={policy}"] + self._robot() + [
            f"--task={task}", f"--duration={v.get('duration_s', 45)}"]
        rename = str(self.tr.get("rename_map") or "").strip()
        if rename:
            args.append(f"--rename_map={rename}")
        args += self._optional(exe, ["--play_sounds=false", "--display_data=false"],
                               ["--strategy.type=base"])
        return args + [str(a) for a in (v.get("extra_args") or [])]

    def rollout_cmd(self, task: str, policy: Optional[Path] = None,
                    hole: Optional[str] = None, bin_: Optional[int] = None) -> List[str]:
        """The full command that moves the arm once.

        With vla.target_conditioning (the default) the arm is run through
        robot/vla_runner.py, which gives the model the target hole and bin as
        numbers and stops the arm when it is back in its start pose.
        """
        args = self.rollout_args(task, policy)
        v = self.cfg["vla"]
        if not v.get("target_conditioning", True):
            return [str(self.exe.get("rollout_executable", "lerobot-rollout"))] + args
        if hole is None or bin_ is None:
            raise ValueError("target_conditioning needs the hole and the bin")
        cmd = [sys.executable, "-m", "robot.vla_runner", "--hole", hole, "--bin", str(int(bin_)),
               "--holes", json.dumps(list(self.cfg["scene"]["holes"])),
               "--bins", str(int(self.cfg["scene"]["bins"])),
               "--min-s", str(float(v.get("auto_stop_min_s", 6)))]
        if not v.get("auto_stop", True):
            cmd.append("--no-auto-stop")
        return cmd + ["--"] + args


class Arm:
    """Runs the trained VLA for one pick-and-place."""

    def __init__(self, cfg: Dict[str, Any], lerobot: Optional[LeRobot] = None,
                 before_move: Any = None) -> None:
        self.cfg = cfg
        self.lr = lerobot or LeRobot(cfg)
        self.before_move = before_move          # e.g. free GPU memory

    def prompt(self, color: Optional[str], hole: str, bin_: int) -> str:
        # The colour is only filled in if someone puts {color} back into the prompt.
        return str(self.cfg["vla"]["prompt"]).format(color=color or "", hole=hole, bin=bin_)

    def ready(self) -> Optional[str]:
        """None if the arm can be used, else a spoken reason."""
        if self.lr.find_policy() is None:
            return "I have no trained model yet, so I cannot move the arm."
        return None

    def move(self, color: Optional[str], hole: str, bin_: int) -> int:
        if self.before_move:
            self.before_move()
        return run(self.lr.rollout_cmd(self.prompt(color, hole, bin_), hole=hole, bin_=bin_))
