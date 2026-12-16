#!/usr/bin/env bash
# VLA study, round 2 (WSL2 Ubuntu, FSDP over 3 GPUs): pi0.5 fine-tuned from lerobot/pi05_base.
#
# Start from a VS Code terminal (Windows PowerShell):
#   wsl -d Ubuntu -- bash /mnt/e/Rahul/Intuitive_Robot/scripts/vla_study/train_round2_pi05_wsl.sh
#   wsl -d Ubuntu -- bash /mnt/e/Rahul/Intuitive_Robot/scripts/vla_study/train_round2_pi05_wsl.sh --resume
# Env vars (optional): GPUS=0,1,3  SEED=1000  BATCH=..  STEPS=..  MAX_RESTARTS=3  RUN_NAME  SAVE_FREQ  LOG_FREQ
#
# Same recipe as train_round2_groot_wsl.sh (see there and docs/vla_study_next_week.md 6b):
# - pi0.5 (~3.6B) only allows float32 or bfloat16 weights; RTX 2080 Ti has no bf16, so float32
#   weights sharded with FSDP (needs >= 2 GPUs, NCCL -> Linux/WSL), CPU offload, fp16 compute.
# - train_expert_only: the PaliGemma VLM (Gemma 2B + SigLIP) is frozen, the ~300M action expert and
#   projections train.
# - pi0.5-specific FSDP fixes (16 Dec 2026, each found in a forward/backward test on GPUs 0,1,3):
#   wrap units = the layer parts pi0.5 calls (see wrap_modules); FSDP params float32, autocast does
#   the fp16 math; no gradient checkpointing; and lerobot_train_fsdp.py keeps the images on the GPU
#   and runs the frozen VLM without autograd. Result: batch 8 per GPU, peak 5.0 GB of 11 GB.
# - Weights only from lerobot/pi05_base (`pretrained_path`); feature names from our dataset
#   (camera1 = overhead, camera2 = wrist), the missing 3rd camera is an empty image.
# - Needs the gated tokenizer google/paligemma-3b-pt-224 (licence accepted on Hugging Face) in the
#   cache in E:\Rahul\model.
# - Loading: each rank needs ~32 GB RAM while it builds the model, so lerobot_train_fsdp.py lets the
#   ranks load one after another (16 Dec 2026: 3 at once = ~98 GB > the 96 GB WSL limit, the run was
#   killed before the first checkpoint). The first ~10 minutes show no training steps; that is normal.
# - Do not run the robot app while this trains: it puts its models on GPUs 0, 1 and 3 too.
# - Outputs: D:\Intuitive Robot VLA Models\outputs\pi05_seed<seed>
set -uo pipefail

GPUS=${GPUS:-0,1,3}
SEED=${SEED:-1000}
BATCH=${BATCH:-8}
OFFLOAD=${OFFLOAD:-true}
STEPS=${STEPS:-15000}
MAX_RESTARTS=${MAX_RESTARTS:-3}
RUN_NAME=${RUN_NAME:-pi05_seed${SEED}}
SAVE_FREQ=${SAVE_FREQ:-2000}
LOG_FREQ=${LOG_FREQ:-200}
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate vla

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPUS" PYTHONUNBUFFERED=1
export HF_HUB_CACHE=/mnt/e/Rahul/model/huggingface/hub HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE="$HOME/.cache/hf_datasets" TORCH_HOME="$HOME/.cache/torch"
export OMP_NUM_THREADS=4

SRC_DS=/mnt/e/Rahul/Intuitive_Robot/datasets/intuitive_pills_48_target_trim2
DS="$HOME/datasets/intuitive_pills_48_target_trim2"
if [ ! -f "$DS/meta/info.json" ]; then
    mkdir -p "$HOME/datasets" && cp -r "$SRC_DS" "$DS"
fi
PI05_BASE=$(ls -d /mnt/e/Rahul/model/huggingface/hub/models--lerobot--pi05_base/snapshots/*/ 2>/dev/null | head -1); PI05_BASE=${PI05_BASE%/}
[ -f "$PI05_BASE/config.json" ] || { echo "lerobot/pi05_base not found in /mnt/e/Rahul/model"; exit 1; }
ls -d /mnt/e/Rahul/model/huggingface/hub/models--google--paligemma-3b-pt-224/snapshots/*/ >/dev/null 2>&1 \
    || { echo "Tokenizer google/paligemma-3b-pt-224 not in /mnt/e/Rahul/model (gated: accept the licence, then download)"; exit 1; }
EPISODES="[$(seq 0 47 | grep -vxE '17|26|39' | paste -sd,)]"

OUT_ROOT="/mnt/d/Intuitive Robot VLA Models/outputs"
OUT="$OUT_ROOT/$RUN_NAME"
mkdir -p "$OUT_ROOT"

latest_ckpt() {
    local d best=""
    for d in "$OUT"/checkpoints/[0-9]*/; do
        [ -f "$d/pretrained_model/train_config.json" ] && [ -f "$d/training_state/training_step.json" ] && best="${d%/}"
    done
    echo "$best"
}

if [ "${1:-}" = "--resume" ]; then
    CK=$(latest_ckpt); [ -z "$CK" ] && { echo "Nothing to resume in $OUT"; exit 1; }
    echo "Resuming from $(basename "$CK")"
    ARGS=(--config_path="$CK/pretrained_model/train_config.json" --resume=true)
    [ -n "${STEPS_OVERRIDE:-}" ] && ARGS+=(--steps="$STEPS_OVERRIDE")   # only for tests
else
    [ -e "$OUT" ] && { echo "$OUT already exists. Use --resume, or another SEED. Nothing was deleted."; exit 1; }
    ARGS=(
        --dataset.repo_id=local/intuitive_pills_48_target_trim2
        --dataset.root="$DS"
        --dataset.episodes="$EPISODES"
        --dataset.image_transforms.enable=true
        --output_dir="$OUT"
        --job_name="vla_study_pi05_seed${SEED}"
        --steps="$STEPS" --batch_size="$BATCH" --num_workers=4 --seed="$SEED"
        --save_checkpoint=true --save_freq="$SAVE_FREQ" --log_freq="$LOG_FREQ"
        --trackio.enable=false
        --policy.type=pi05
        --policy.pretrained_path="$PI05_BASE"
        --policy.empty_cameras=1
        --policy.train_expert_only=true
        --policy.freeze_vision_encoder=true
        # No gradient checkpointing: with the frozen VLM run without autograd there is little to
        # save, and its recompute did not mix with FSDP here (CheckpointError, then OOM).
        --policy.gradient_checkpointing=false
        --policy.dtype=float32
        --policy.scheduler_decay_steps="$STEPS"
        --policy.device=cuda --policy.push_to_hub=false
        --parallelism.dp_shard="$NPROC"
        --accelerator.fsdp.cpu_offload="$OFFLOAD"
        --accelerator.init_process_group.backend=cpu:gloo,cuda:nccl
        --accelerator.mixed_precision=fp16
        # FSDP param_dtype float32: the gathered weights stay float32, autocast (mixed_precision=fp16)
        # does the fp16 math, so no per-unit input casting. pi0.5 reads o_proj.weight.dtype inside
        # its layers; with fp16 FSDP params that dtype depends on whether the unit is gathered at
        # that moment (16 Dec 2026: CheckpointError, forward and recompute disagreed).
        --accelerator.fsdp.mixed_precision_policy.param_dtype=float32
        --accelerator.fsdp.mixed_precision_policy.reduce_dtype=float32
        --accelerator.fsdp.mixed_precision_policy.cast_forward_inputs=false
        # FSDP2 gathers a unit's weights only when the unit itself is CALLED. pi0.5's joint layer
        # (compute_layer_complete) never calls the decoder layer; it calls its parts directly
        # (input_layernorm, q/k/v/o_proj, mlp). So the units are those parts, not the layer.
        # 16 Dec 2026: wrapping _PiGemmaDecoderLayerBase failed at step 1 ("mixed torch.Tensor and DTensor").
        '--accelerator.fsdp.wrap_modules=["PiGemmaRMSNorm","Linear","SiglipEncoderLayer","Embedding"]'
    )
fi

echo "pi0.5  GPUs=$GPUS (FSDP x$NPROC)  seed=$SEED  batch/GPU=$BATCH  steps=$STEPS  out=$OUT"
restarts=0
while true; do
    torchrun --standalone --nproc_per_node="$NPROC" "$(dirname "$0")/lerobot_train_fsdp.py" "${ARGS[@]}"
    code=$?
    [ $code -eq 0 ] && { echo "Training finished: $OUT"; exit 0; }
    [ $restarts -ge "$MAX_RESTARTS" ] && { echo "Training failed (exit $code) after $restarts restarts."; exit $code; }
    CK=$(latest_ckpt); [ -z "$CK" ] && { echo "Training failed (exit $code) before the first checkpoint; not restarting."; exit $code; }
    restarts=$((restarts + 1))
    echo "Training stopped (exit $code). Automatic restart $restarts of $MAX_RESTARTS from $(basename "$CK") in 30 s..."
    sleep 30
    ARGS=(--config_path="$CK/pretrained_model/train_config.json" --resume=true)
    [ -n "${STEPS_OVERRIDE:-}" ] && ARGS+=(--steps="$STEPS_OVERRIDE")
done
