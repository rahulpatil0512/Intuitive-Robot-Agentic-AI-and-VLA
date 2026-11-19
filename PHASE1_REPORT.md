# Phase 0 + Phase 1 report (19 Nov 2026)

Nothing in this phase moved the arm or trained a model. The working v1 setup
(env `gpu`, folder `lerobot/`, LeRobot 0.6.2) was not changed.

## Phase 0: GitHub

- Repository (private): https://github.com/rahulpatil0512/Intuitive-Robot-Agentic-AI-and-VLA
- Commits: `d2143ff` = v1 exactly as it worked (tag **`v1-working`**), `1273af4` = Phase 1.
- Author: `Rahul Patil` with GitHub's private "noreply" address, so your real e-mail is
  not in the history.
- `.gitignore`: secrets, `datasets/`, `outputs/`, `models/`, `logs/`, `data/*.png`,
  `lerobot/`, `lerobot_latest/`, backups, caches, big file types (`*.safetensors`, `*.mp4`, ...).
- `LICENSE` (MIT, Rahul Patil). README: install steps fixed, exact LeRobot version written in.
- New: `third_party/lerobot-v0.6.2-ef88d4e-local-changes.patch`, your 619 lines of local LeRobot
  changes. Without it v1 could not be rebuilt from GitHub (LeRobot itself is not in the repo).

**Pushed files (31, largest 32 KB):** `.gitignore`, `LICENSE`, `PLAN.md`, `README.md`,
`config.yaml`, `main.py`, `requirements.txt`, `requirements_v2.txt`, `data/scene.json`,
`robot/*.py` (14 files), `tests/__init__.py`, `tests/test_all.py`,
`third_party/lerobot-v0.6.2-ef88d4e-local-changes.patch`, and `.gitkeep` in `data/`,
`datasets/`, `logs/`, `models/`, `outputs/`. (This report is pushed with the same check.)

**Secret check (every file of every commit, and the commit messages):** clean.
Hits were only normal words: `token` (a Python variable in `language.py`, AI "tokens" in the
LeRobot patch, the package `tokenizers`), the ignore rules themselves, and the words
"secret check" / "no keys, passwords" in the docs. No key, no e-mail address, no `C:\Users\...`
path. Only personal item: the Hugging Face name `rahul0512` in `config.yaml` (dataset name).

## Phase 1: new env + LeRobot 0.7.0

| Check | Result |
|---|---|
| LeRobot | **v0.7.0** (newest release, commit 410c095, 5 Nov 2026) in `lerobot_latest/`, editable, extras `smolvla,feetech,training,hardware` |
| Env | `robot_v2`, Python 3.12.16, torch 2.11.0+cu128 (same as `gpu`), all versions pinned in `requirements_v2.txt` |
| `torch.cuda.is_available()` | True, 2 GPUs, both RTX 2080 Ti |
| fp16 matmul 4096x4096 | 3.6 ms = 38.5 TFLOPS, result finite |
| `lerobot-train/rollout/record --help` | all start (exit 0) |
| `pip check` / wrong-Python binaries | no problems / 0 files |
| Old checkpoint 020000 in 0.7.0 (`check-model`) | **81 % target accuracy** (32 checks), target effect 0.078. Same as v1. |
| `make-target-dataset` with 0.7.0 (into a scratch folder) | 48 episodes, 12-number state, 6 per target, 42 sentences repaired. State, actions, task texts and state names **identical** to today's `_target` copy |
| `check-labels` | 25 of 48 "move like their label", **same result as in v1** (not a porting problem, see open problems) |
| `train --dry-run` | works; all paths on E:\ |
| `check` | all OK (the old `--policy.*` false alarm is gone) |
| Tests | **33 passed, 1 skipped in BOTH envs** (`gpu` and `robot_v2`) |
| Datasets | fingerprint before/after: 0 of 2155 files in `Recorded_Data` changed |

Code changes (one code base for both envs):
- LeRobot 0.7 replaced `--wandb.*` by `--trackio.*`. The old flag would stop every 0.7 training at
  start. `robot/lerobot_cli.py` now translates it only when the installed LeRobot needs it, so env
  `gpu` still gets exactly the v1 command.
- A test hard-coded `duration_s: 45`; your `config.yaml` now says 60 (changed today 14:27), so the
  test failed in BOTH envs. The test now reads the value from the config.

Checked in the 0.7.0 code (for Phase 2): `RolloutController` (start / reset / stop / set_task),
`LinkedEvent`, plugin packages `lerobot_robot_*`, `modify_features` / `recompute_stats` /
`modify_tasks` (same arguments). **New:** the state vector takes every float value of the robot,
the `.pos` rule is gone (our names still work). Dataset format is still v3.0, so nothing is converted.

## GPUs (`nvidia-smi` + Windows Device Manager)

| Card | Model | Memory | Compute | bfloat16 | Driver / CUDA | State |
|---|---|---|---|---|---|---|
| GPU 0, PCI bus 102 | RTX 2080 Ti | 11264 MiB | 7.5 (Turing) | no (only emulated, slow) | 610.88 / 13.3 | **works** (also drives the screens, ~1.9 GB used) |
| GPU 1, PCI bus 179 | RTX 2080 Ti | 11264 MiB | 7.5 | no | 610.88 / 13.3 | **works**, empty |
| PCI bus 23 | RTX 2080 Ti | - | - | - | - | **error code 43** |
| PCI bus 101 | RTX 2080 Ti | - | - | - | - | **error code 43** |

Code 43 = Windows stopped the card because it reported a fault. Typical causes: power cable,
riser or slot, driver. This needs hands-on work (you or the lab admin).

## Model feasibility (11 GB card, no bfloat16)

"measured" = counted here. "published" = from the model's paper / model card. Memory numbers
are **estimates** until each model is really run (Phase 2/5).

| Model | Params | Train memory | Inference memory | 1 card, 11 GB, no bf16? | With 2 cards |
|---|---|---|---|---|---|
| ACT | **51.6 M** (measured, our 2 cameras) | ~4-7 GB | <1 GB | **yes** | not needed; 2 trainings in parallel |
| Diffusion Policy | ~260 M (published) | ~6-10 GB | ~1-2 GB | **yes** (maybe batch 8) | not needed |
| smolVLA | **450 M** (measured, weights stored bf16) | trained here, batch 16 | ~2 GB | **yes, proven** | DDP faster? (Windows: test) |
| X-VLA 0.9B | ~0.9 B (published) | ~15 GB+ full fine-tune | ~2-3 GB fp16 | inference yes, training **no** | FSDP over 2 cards: maybe, untested on Windows |
| pi0 | ~3.3 B (published) | ~50 GB+ full, ~20 GB+ LoRA | ~7-8 GB fp16 (trained in bf16, fp16 may overflow) | **no** (inference: risky test) | still no |
| pi0.5 | ~3.3 B (published) | like pi0 | like pi0 | **no** | still no |
| GR00T N1.5 | ~3 B (published) | ~20 GB+ even with frozen backbone | ~7 GB | **no** (also needs flash-attention = newer GPU, `decord` on Windows) | still no |
| MolmoAct2, Cosmos3, WALL-OSS, ... | 2-7 B | far over | far over | **no** | no |

Realistic here: **ACT, Diffusion Policy, smolVLA**. To try: X-VLA (inference; training only if
FSDP works on Windows). Not realistic without a bigger GPU (24-48 GB, Ampere or newer):
pi0, pi0.5, GR00T.

## Open problems

1. **2 of 4 GPUs dead (code 43).** The 4-GPU plan of section 3.7 needs them. With 2 cards:
   GPU 0 = VLA, GPU 1 = LLM + VLM (must measure if both 7B models fit), Whisper on CPU or GPU 1.
2. **TorchCodec cannot find FFmpeg** in `robot_v2`, so video decoding falls back to PyAV
   (works, slower). Fix = install FFmpeg into `robot_v2` (needs your OK: "install").
3. **Extras for the other models not installed** (`diffusion`, `pi`, `xvla`, `groot`) because of
   "install nothing else". Needed to measure the table above for real.
4. **1 GPU vs 2 GPUs training speed not measured** (counts as training). On Windows only the slow
   "gloo" backend exists (no NCCL), so 2 GPUs may not be faster. Plan B: two separate trainings.
5. Windows `--policy.path=lerobot/smolvla_base` bug: the 0.7.0 code still does `Path(policy_path)`,
   so it is probably still there. We keep the local `models/smolvla_base` (works). Not tested live.
6. `check-labels` flags 23 episodes in both versions. The check compares whole movements with an
   average and is coarse; the model's 81 % says the labels are mostly right. Low priority.
7. The smolVLA weights are stored in bf16; on Turing this costs speed. Measure fp16 in Phase 5.

## Plan for Phase 2 (after your OK)

1. With your OK: FFmpeg for TorchCodec, the model extras, and the 1-vs-2-GPU training test.
2. GPU plan for 2 cards, **measured** (memory and speed of VLA, LLM, VLM, Whisper); Ollama
   pinned to GPU 1 (`CUDA_VISIBLE_DEVICES`, own port in config.yaml).
3. Robot plugin `so101_target`: SO-101 + 6 target numbers + thread-safe `set_target()`, no monkeypatching.
4. One persistent runtime: `RolloutController` + RTC, model loaded once, warm-up before the greeting.
5. Stall detector (restart the policy state, no reload), safety watchdog (180 s, in config),
   emergency stop (key + "stop"). Switch point `rest` first.
6. Tests with a simulated robot, then on the robot WITH you: single moves, then 3 pills in a row.
