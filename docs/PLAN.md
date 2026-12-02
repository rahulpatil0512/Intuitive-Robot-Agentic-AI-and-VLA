# Plan - Phase 1: safety net + new env + latest LeRobot

Goal: a second, separate setup (`robot_v2` + LeRobot 0.7.0) in which all project
tools work. The working v1 setup (`gpu` env + `lerobot/` 0.6.2) is never touched.

## Facts found before starting (19 Nov 2026)

- Latest LeRobot release: **v0.7.0** (commit 410c095, 5 Nov 2026). Cloned to `lerobot_latest/`.
- **Only 2 of the 4 GPUs work.** All 4 are RTX 2080 Ti (11 GB, sm_75). Windows shows
  2 of them with error **code 43** (PCI bus 23 and 101). `nvidia-smi` and PyTorch see 2.
  This is hardware or driver level. Needs the lab admin / Rahul (see "Risks").
- LeRobot 0.7.0 has what section 3.2 needs: `RolloutController` (start / reset / stop /
  set_task), `LinkedEvent`, plugins named `lerobot_robot_*`.
- The state vector in 0.7.0 takes **every float feature** of the robot (the `.pos`
  rule is gone). The target names can stay as they are, so the trained data still fits.
- `modify_features`, `recompute_stats`, `modify_tasks` exist with the same arguments.
- The Windows `--policy.path=lerobot/smolvla_base` bug is probably still there
  (`configs/train.py` still uses `Path(policy_path)`). Keep the local `models/smolvla_base`.
- Multi-GPU training = `torchrun` / `accelerate launch` (DDP, FSDP via `--parallelism.*`).
  On Windows only the slow "gloo" backend exists (no NCCL). Must be measured.

## Steps

| # | Step | Files | Check |
|---|---|---|---|
| 1 | GitHub repo, `v1-working` tag, push | `.gitignore`, `LICENSE`, `README.md` | URL + secret check |
| 2 | env `robot_v2`: torch 2.11.0+cu128 (same as `gpu`), LeRobot 0.7.0 `-e .[smolvla,feetech,training,hardware]` | - | `cuda.is_available`, fp16 matmul, `lerobot-train/rollout --help` |
| 3 | extras for the other models: `diffusion`, `pi`, `xvla`, `groot` (one at a time, note what fails on Windows) | - | import each policy class |
| 4 | project packages in the new env (Whisper, Kokoro, LangGraph, ...) | `requirements_v2.txt` (pinned, `pip freeze`) | `pip check`, scan for wrong `cp3xx` files |
| 5 | port the tools: `make-target-dataset`, `check-labels`, `check-model`, `train`, `record`, `test-vla` to 0.7.0 | `robot/lerobot_cli.py`, `robot/target_dataset.py`, `robot/check_model.py` | `train --dry-run`, `check` |
| 6 | old checkpoint 020000 in the new LeRobot | - | `check-model` (v1 result: 81 %) |
| 7 | dataset conversion test into a NEW folder (`..._target_v2test`), compare with today's `_target` | - | same 12-number state, same tasks |
| 8 | `nvidia-smi` report + model feasibility table (params, train / inference memory, fits 11 GB without bf16?) | `docs/feasibility.md` | measured where possible, marked "estimate" otherwise |
| 9 | 2-GPU training smoke test: 50 steps on 1 GPU vs 2 GPUs, steps/s | - | numbers in the table |
| 10 | tests green in BOTH envs, commit, push | `tests/` | `pytest` |

**Status 19 Nov 2026:** done except step 3 (extra model packages: not installed,
"install nothing else") and step 9 (2-GPU training test: counts as training).
Both moved to the start of Phase 2, after Rahul's OK. Details: `PHASE1_REPORT.md`.

How the old and new setup live side by side: one code base. The code detects
the LeRobot version and uses the right way for each. `python main.py` in env
`gpu` = v1 behaviour, in env `robot_v2` = new behaviour. (If this gets messy, the
fallback is a git branch.)

## Risks (honest)

- **2 GPUs, not 4.** The GPU plan of section 3.7 needs 4. With 2: GPU 0 = VLA,
  GPU 1 = LLM + VLM (both 7B models fit in 11 GB only just, must measure),
  Whisper on CPU or GPU 1. Fixing the 2 broken cards: check power cables, risers /
  slots and the driver; that is hands-on work for you or the lab admin.
- **Multi-GPU training on Windows** may be slow or fail (gloo only). Plan B: two
  separate trainings on the 2 GPUs at the same time (always works).
- **Old checkpoint in 0.7.0** may not load (config or processor format changes).
  Then it stays usable only in env `gpu`, and Phase 5 retrains anyway.
- **Turing (sm_75)**: PyTorch says bf16 "supported", but it is emulated and slow.
  Models that need bf16 for memory (pi0, pi0.5, GR00T, X-VLA) will likely not fit.
- **Windows** packages: `decord` (GR00T), flash-attention and some kernels may have
  no Windows wheels. Those models are then marked "not possible here".
- Nothing in this phase moves the arm or starts a long training.
