# VLA study, next week: pi0.5, GR00T N1.7, VLA-JEPA (plan only)

Written 11 Dec 2026. **Nothing here was installed or trained.** No login was made and no token
was used: model information below was read from Hugging Face's public metadata (anonymous).

## 1. Is WSL2 installed? Does CUDA work inside it?

| Check | Result |
|---|---|
| WSL | **Installed, version 2**, default distribution **Ubuntu 26.04 LTS** (was stopped) |
| GPUs inside WSL (`nvidia-smi` in Ubuntu) | **All 4 RTX 2080 Ti visible** (the Windows driver's WSL CUDA library `/usr/lib/wsl/lib/libcuda.so` is there) |
| CUDA from PyTorch inside WSL | **Not tested yet**: Ubuntu has no conda, no PyTorch, no CUDA toolkit; only the system Python 3.14 |
| Resources for WSL | 62 GB RAM, 36 CPU threads, 954 GB free disk |

So: the driver side works. Next week, step 1 is a Python env inside WSL (Miniconda, Python 3.12,
`torch 2.11 + cu128`, LeRobot 0.7.0 from a **separate clone inside WSL**, not the Windows folder),
then `torch.cuda.device_count() == 4` and a 2-GPU NCCL all-reduce test.

**Multi-GPU risk in WSL2:** NCCL runs in WSL2, but peer-to-peer GPU transfers are not available
there; NCCL falls back to shared memory (often needs `NCCL_P2P_DISABLE=1`). It works but is slower.
Test it before any long run. (On Windows itself multi-GPU training failed on 26 Nov: no NCCL,
and gloo crashed on GPU tensors.)

## 2. Do these models fit on 3 × 11 GB without bfloat16?

Turing (RTX 2080 Ti) has **no native bfloat16** (emulated = slow). pi0.5 and GR00T accept only
`float32` or `bfloat16` as their storage dtype, so their weights must be **float32** (4 bytes per
parameter). VLA-JEPA also accepts `float16`. Mixed precision (`--accelerator.mixed_precision=fp16`)
can still save activation memory.

Rough memory per GPU (estimates, to be measured; Adam = 8 bytes per trainable parameter,
gradients = 4 bytes, FSDP over 3 GPUs divides weights, gradients and optimizer by 3):

| Model | Parameters | Weights fp32 | Trainable (frozen backbone) | Per GPU with FSDP × 3 (weights + grads + Adam) | Single 11 GB GPU? |
|---|---|---|---|---|---|
| pi0.5 | ~3.6 B (repo 14.5 GB fp32) | ~14.4 GB | action expert ~0.3 B (`train_expert_only`) | ~4.8 + ~1.6 = **~6.4 GB** + activations (gradient checkpointing) | **No** (weights alone > 11 GB) |
| GR00T N1.7 | ~3 B (repo 6.9 GB, stored bf16) | ~12 GB | projector + diffusion head (~0.5–1 B) | ~4 + up to ~5 = **~6–9 GB** + activations | **No** (fp32 weights > 11 GB) |
| VLA-JEPA | ~2 B LM (Qwen3-VL-2B) + V-JEPA2 ViT-L (~0.3 B) + heads | ~10 GB (fp16: ~5 GB) | heads only (`freeze_qwen=true`) | not needed if fp16 works | **Maybe** in fp16 with the backbone frozen |

Activations depend on image size and batch: start with batch 2–4, gradient checkpointing on,
images 224×224, and measure with a 200-step smoke test like the 11 Dec ones.

## 3. Policy type, freezing / LoRA and launch command per model

LeRobot 0.7.0 (our version) launches FSDP with **plain `torchrun`** and `--parallelism.dp_shard=N`
(the old `accelerate launch --config_file fsdp.yaml` is rejected). LoRA is built in: `--peft.r=16`
(or `--policy.use_peft=true`), PEFT library needed (`peft>=0.18,<1.0`).

### pi0.5 (`--policy.type=pi05`, base `lerobot/pi05_base`)
- Freezing: `--policy.train_expert_only=true` (VLM frozen, action expert + projections train);
  `--policy.gradient_checkpointing=true`; `--policy.dtype=float32`.
- LoRA alternative: `--peft.r=16` (pi0.5 has default LoRA target modules), still FSDP because the
  fp32 base weights do not fit one card.
- Launch (inside WSL, env with LeRobot 0.7.0 + `lerobot[pi]` extras):
  ```bash
  NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1,3 torchrun --nproc_per_node=3 -m lerobot.scripts.lerobot_train \
    --policy.path=models/pi05_base --policy.dtype=float32 --policy.train_expert_only=true \
    --policy.gradient_checkpointing=true --parallelism.dp_shard=3 --accelerator.mixed_precision=fp16 \
    --dataset.root=... --batch_size=2 --steps=... --policy.push_to_hub=false --trackio.enable=false
  ```

### GR00T N1.7 (`--policy.type=groot`, base `nvidia/GR00T-N1.7-3B`)
- Freezing: `--policy.tune_llm=false --policy.tune_visual=false` (defaults), projector + diffusion
  head train; `--policy.embodiment_tag=new_embodiment` (the SO-101 tag in the docs).
- LoRA alternative: `--policy.lora_rank=16` (GR00T's own LoRA option).
- Launch: as pi0.5 with `--policy.type=groot --policy.base_model_path=nvidia/GR00T-N1.7-3B`
  (or a local copy), `--parallelism.dp_shard=3`, `lerobot[groot]` extras (needs `decord`, `dm-tree`,
  `timm`; `decord` has Linux wheels, another reason for WSL).

### VLA-JEPA (`--policy.type=vla_jepa`, weights `ginwind/VLA-JEPA`)
- Freezing: `--policy.freeze_qwen=true` → this also **switches off the world model** (no gradient
  reaches it) and LeRobot warns that the frozen read-out tokens cannot adapt to a new robot, so
  quality may drop. Keep `--policy.resize_images_to=[224,224]` (published setting; native size can
  exhaust memory).
- Try first on ONE GPU: `--policy.dtype=float16 --policy.freeze_qwen=true`, batch 2; only if it
  does not fit, FSDP with `torchrun ... --parallelism.dp_shard=3`.
- Extras: `lerobot[vla_jepa]` (transformers, diffusers, qwen-vl-utils).

## 4. Licences and logins (do NOT log in from here; you decide and do it yourself)

| Model / file it downloads | Gated on Hugging Face? | Licence |
|---|---|---|
| `lerobot/pi05_base` | no | Gemma |
| `google/paligemma-3b-pt-224` (pi0.5's tokenizer) | **yes, manual approval** | Gemma - **accept the licence on the Hub and log in** before pi0.5 can run |
| `nvidia/GR00T-N1.7-3B` | no | NVIDIA Open Model License |
| `nvidia/Cosmos-Reason2-2B` (GR00T N1.7's backbone) | **yes, automatic after accepting** | NVIDIA licence - **accept on the Hub and log in** if LeRobot downloads it |
| `ginwind/VLA-JEPA` | no | Apache 2.0 (repo is 24.7 GB: download only the checkpoint you need) |
| `Qwen/Qwen3-VL-2B-Instruct` | no | Apache 2.0 |
| `facebook/vjepa2-vitl-fpc64-256` | no | MIT |

The GR00T docs also show `hf auth login`, but that is for uploading the trained model; we do not
upload (`push_to_hub=false`).

## 5. Verdict

| Model | Verdict | Why |
|---|---|---|
| **pi0.5** | **Risky** | Does not fit one 11 GB card in fp32. Needs FSDP across 3 GPUs in WSL2 (NCCL without P2P), the gated PaliGemma tokenizer, and fp32 weights (no bf16): ~6–7 GB per GPU before activations, slow. Feasible on paper; expect several setup days. |
| **GR00T N1.7** | **Risky** | Same FSDP/WSL2 path; fp32 weights ~12 GB; gated Cosmos backbone; `decord` dependency (Linux). The trainable head is large. LoRA (`lora_rank`) lowers the risk. |
| **VLA-JEPA** | **Risky, best chance of the three** | May fit ONE card in fp16 with the backbone frozen (no FSDP needed), but freezing disables its world model and LeRobot warns it adapts poorly to a new robot - the result may not show what the model can really do. |
| (none) | "Won't fit" | None is impossible with FSDP × 3; all three are impractical on ONE 11 GB card in fp32. |

## 6. Measured today (round 1, single GPU each) and what it means for next week

200-step smoke tests in env `robot_vla`, 3 runs in parallel, fp32 weights:

| Model | Batch | s/step | Peak GPU memory | Notes |
|---|---|---|---|---|
| EVO-1 stage 1 (775M, 122M trainable) | 8 | 1.40 | 8.6 GB | batch 16 spilled (14 s/step); `use_amp` hard-codes bf16 → off, fp16 via accelerator |
| EVO-1 stage 2 (all 775M trainable) | - | - | - | not run: fp32 weights + grads + Adam alone ≈ 12.4 GB > 11 GB |
| X-VLA soft-prompt (879M, 311M trainable) | 6 | 0.69 | 10.6 GB | batch 8 = 10.9 GB, at the limit |
| Multitask DiT (249M, 186M trainable) | 8 | 0.55 | 9.1 GB | batch 16 spilled (50 s/step) |

Lessons that carry over to pi0.5 / GR00T / VLA-JEPA:
- **No OOM error on Windows**: past 11 GB the driver pages to system RAM and a step gets 10-50x
  slower. Judge every smoke test by s/step, not only by "did it crash". (WSL2 uses the same
  Windows driver; check whether it behaves the same.)
- Even sub-1B models at batch 6-8 nearly fill 11 GB in fp32, so for the 2-3.6B models FSDP
  alone will not be enough: plan batch 1-2 with gradient checkpointing and fp16 autocast.
- Checkpoints contain the full fp32 model + Adam state: pi0.5 ≈ 14.4 + ~2.4 GB ≈ 17 GB per
  checkpoint. With a checkpoint every 2,000 steps the disk fills fast: save less often.
- A conda clone's `Scripts\lerobot-train.exe` still runs the source env's Python: call
  `<env>\python.exe -m lerobot.scripts.lerobot_train`.
- On Windows `--policy.path=lerobot/xvla-base` breaks (becomes `lerobot\xvla-base`); download to
  `models/` and pass the local path. Inside WSL this should not happen.

## 6b. What actually happened (13 Dec 2026, round 2)

Chosen: VLA-JEPA and GR00T N1.7 (pi0.5 postponed: PaliGemma needs a manual licence review).

- **VLA-JEPA** runs on ONE GPU on Windows (no FSDP needed): `lerobot/VLA-JEPA-Pretrain`, Qwen3-VL
  frozen in fp16 (this disables the world model), DiT action head (155M) in fp32, new action/state
  layers via `reinit_modules`. Batch 6, 0.6 s/step, ~9.5 GB. Script `scripts/vla_study/train_round2_vla_jepa.ps1`.
- **GR00T N1.7** needed WSL2 + FSDP over GPUs 0,1,3, and five fixes before it trained at a usable speed:
  1. Every rank first moved the full fp32 model (12 GB) to its GPU → built on CPU instead
     (`scripts/vla_study/lerobot_train_fsdp.py`), FSDP2 then places one shard per GPU.
  2. Even with the backbone frozen GR00T trains **1.62B** params (DiT 1.08B) → LoRA r=16 on the
     action-head transformer blocks + full training of the embodiment encoders/decoder (344M trainable).
     LoRA requires `--policy.pretrained_path` = the LOCAL raw NVIDIA snapshot folder.
  3. The Qwen embedding and embodiment encoders stayed in the unsharded FSDP root (~4 GB per GPU)
     → added to `wrap_modules`.
  4. Memory at the 11 GB edge (Windows driver pages to RAM, 40 s/step) → FSDP CPU offload
     (`cpu_offload=true`, process group `cpu:gloo,cuda:nccl`).
  5. **GR00T computes under bf16 autocast by default (`use_bf16=True`)**: emulated on Turing, ~15x
     slower → `--policy.use_bf16=false` (fp16 autocast instead). 80 s/step → 5.5 s/step.
  Result: batch 8 per GPU (24 per step), 5.5 s/step, 8.5 GB per GPU, ~66 GB RAM while loading
  (WSL memory limit raised to 96 GB). 15,000 steps ≈ 23 h. Script `scripts/vla_study/train_round2_groot_wsl.sh`.
- WSL Ubuntu was moved to `D:\Intuitive Robot VLA Models\wsl_ubuntu` (C: was full); NCCL over 3 GPUs
  in WSL works (no P2P needed). Round-2 outputs: `D:\Intuitive Robot VLA Models\outputs`.

## 7. Dataset copy without the 6 target numbers (for real language following)

Plan: a NEW copy `datasets/intuitive_pills_48_trim2_notarget` made from
`intuitive_pills_48_target_trim2` with LeRobot's dataset tools: drop the 6 `target_*` state
features (state = 6 joints), keep the repaired task texts ("Pick the pill from the top right hole and
place it in bin 2."), recompute statistics. The original and the `_target` copies stay unchanged.
Then a model trained on it can only find the target from the language - a real test of language
following (v1 showed that without target numbers the first smolVLA ignored the text: it always went
to the top left hole). Do this first next week; it is cheap and makes the study more meaningful.
