#!/usr/bin/env bash
# VLA study, round 2 (WSL2 Ubuntu, 3 GPUs with FSDP): GR00T N1.7 fine-tuned from nvidia/GR00T-N1.7-3B.
#
# Start from a VS Code terminal (Windows PowerShell):
#   wsl -d Ubuntu -- bash /mnt/e/Rahul/Intuitive_Robot/scripts/vla_study/train_round2_groot_wsl.sh
#   wsl -d Ubuntu -- bash /mnt/e/Rahul/Intuitive_Robot/scripts/vla_study/train_round2_groot_wsl.sh --resume
# Env vars (optional): GPUS=0,1,3  SEED=1000  BATCH=..  STEPS=..  MAX_RESTARTS=3  RUN_NAME  SAVE_FREQ  LOG_FREQ
#
# Why WSL: the 3B model does not fit one 11 GB card in float32 (RTX 2080 Ti has no bf16), so it is
# sharded over 3 GPUs with FSDP, which needs NCCL (Linux only). One-time setup: wsl_setup.sh.
# - Backbone (Cosmos-Reason2-2B / Qwen3-VL) frozen (tune_llm=false, tune_visual=false, defaults).
#   Action head: LoRA (rank 16) on its DiT / VL-self-attention blocks + full training of the
#   embodiment-specific state/action encoders, action decoder and position embedding.
#   Weights float32, fp16 autocast with loss scaling.
# - The policy is built on CPU and then sharded (lerobot_train_fsdp.py); needs ~66 GB RAM while loading.
# - GPUs 0,1,3 (GPU 2 drives the screens and runs VLA-JEPA on Windows).
# - Measured 13 Dec 2026 (GPUs 0,1,3, batch 8/GPU = 24 per step): 5.5 s/step, 8.5 GB peak per GPU,
#   ~66 GB RAM peak while loading (WSL limit raised to 96 GB in C:\Users\<you>\.wslconfig).
#   15,000 steps ~ 23 h (360k samples, like X-VLA in round 1). Checkpoint ~4 GB every 2,000 steps.
# - Outputs: D:\Intuitive Robot VLA Models\outputs\groot_seed<seed>
# - Models are read offline from the cache in E:\Rahul\model (downloaded on Windows).
set -uo pipefail

GPUS=${GPUS:-0,1,3}
SEED=${SEED:-1000}
BATCH=${BATCH:-8}
LORA_R=${LORA_R:-16}
OFFLOAD=${OFFLOAD:-true}   # FSDP CPU offload: shards, grads, Adam in RAM (GPU memory only for working layers)
STEPS=${STEPS:-15000}
MAX_RESTARTS=${MAX_RESTARTS:-3}
RUN_NAME=${RUN_NAME:-groot_seed${SEED}}
SAVE_FREQ=${SAVE_FREQ:-2000}
LOG_FREQ=${LOG_FREQ:-200}
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate vla

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPUS" PYTHONUNBUFFERED=1
export HF_HUB_CACHE=/mnt/e/Rahul/model/huggingface/hub HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE="$HOME/.cache/hf_datasets" TORCH_HOME="$HOME/.cache/torch"
export OMP_NUM_THREADS=4

# Dataset: local copy inside the Linux disk (fast reads); the original on E: is only read.
SRC_DS=/mnt/e/Rahul/Intuitive_Robot/datasets/intuitive_pills_48_target_trim2
DS="$HOME/datasets/intuitive_pills_48_target_trim2"
if [ ! -f "$DS/meta/info.json" ]; then
    mkdir -p "$HOME/datasets" && cp -r "$SRC_DS" "$DS"
fi
GROOT_BASE=$(ls -d /mnt/e/Rahul/model/huggingface/hub/models--nvidia--GR00T-N1.7-3B/snapshots/*/ 2>/dev/null | head -1); GROOT_BASE=${GROOT_BASE%/}
[ -f "$GROOT_BASE/config.json" ] || { echo "nvidia/GR00T-N1.7-3B not found in /mnt/e/Rahul/model"; exit 1; }
EPISODES="[$(seq 0 47 | grep -vxE '17|26|39' | paste -sd,)]"

OUT_ROOT="/mnt/d/Intuitive Robot VLA Models/outputs"
OUT="$OUT_ROOT/$RUN_NAME"
mkdir -p "$OUT_ROOT"

latest_ckpt() {  # newest complete numbered checkpoint, empty if none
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
        --job_name="vla_study_groot_seed${SEED}"
        --steps="$STEPS" --batch_size="$BATCH" --num_workers=4 --seed="$SEED"
        --save_checkpoint=true --save_freq="$SAVE_FREQ" --log_freq="$LOG_FREQ"
        --trackio.enable=false
        --policy.type=groot
        --policy.base_model_path="$GROOT_BASE"
        --policy.pretrained_path="$GROOT_BASE"   # local raw NVIDIA checkpoint: marks a fine-tune (needed for LoRA), GR00T builds fresh processors
        --policy.embodiment_tag=new_embodiment
        --policy.tune_llm=false --policy.tune_visual=false
        --policy.dtype=float32
        --policy.use_bf16=false   # GR00T default computes under bf16 autocast: emulated on RTX 2080 Ti (~100x slower); use fp16 instead
        --policy.device=cuda --policy.push_to_hub=false
        --parallelism.dp_shard="$NPROC"
        --accelerator.fsdp.cpu_offload="$OFFLOAD"
        --accelerator.init_process_group.backend=cpu:gloo,cuda:nccl   # offloaded (CPU) tensors need gloo for collectives
        --accelerator.mixed_precision=fp16
        --accelerator.fsdp.mixed_precision_policy.param_dtype=float16    # gather + compute weights in fp16 (half the traffic and memory)
        --accelerator.fsdp.mixed_precision_policy.reduce_dtype=float32   # gradients reduced in fp32; master weights stay fp32
        '--accelerator.fsdp.wrap_modules=["Qwen3VLTextDecoderLayer","Qwen3VLVisionBlock","BasicTransformerBlock","MultiEmbodimentActionEncoder","CategorySpecificMLP","Embedding"]'   # also shard the big embedding + embodiment encoders (else ~4 GB unsharded root per GPU)
        # Even with the backbone frozen, GR00T N1.7 trains 1.62B params (DiT 1.08B): fp32 weights +
        # grads + Adam ~10.7 GB per GPU on 3 GPUs before activations -> OOM. So: LoRA on the action-head
        # transformer blocks + full training of the small embodiment-specific encoders/decoders.
        --peft.method_type=LORA --peft.r="$LORA_R" --peft.lora_alpha="$LORA_R"
        '--peft.target_modules=.*action_head\.(model|vl_self_attention)\.transformer_blocks\.[0-9]+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.(0\.proj|2))'
        '--peft.full_training_modules=["action_encoder","action_decoder","state_encoder","position_embedding"]'
    )
fi

echo "GR00T N1.7  GPUs=$GPUS (FSDP x$NPROC)  seed=$SEED  batch/GPU=$BATCH  steps=$STEPS  out=$OUT"
restarts=0
while true; do
    # lerobot_train_fsdp.py: builds the policy on CPU so FSDP shards it onto the GPUs (no full copy per GPU).
    torchrun --standalone --nproc_per_node="$NPROC" "$(dirname "$0")/lerobot_train_fsdp.py" "${ARGS[@]}"
    code=$?
    [ $code -eq 0 ] && { echo "Training finished: $OUT"; exit 0; }
    [ $restarts -ge "$MAX_RESTARTS" ] && { echo "Training failed (exit $code) after $restarts restarts."; exit $code; }
    CK=$(latest_ckpt); [ -z "$CK" ] && { echo "Training failed (exit $code) before the first checkpoint; not restarting."; exit $code; }
    restarts=$((restarts + 1))
    echo "Training stopped (exit $code). Automatic restart $restarts of $MAX_RESTARTS from $(basename "$CK") in 30 s..."
    sleep 30
    ARGS=(--config_path="$CK/pretrained_model/train_config.json" --resume=true)
    [ -n "${STEPS_OVERRIDE:-}" ] && ARGS+=(--steps="$STEPS_OVERRIDE")   # only for tests
done
