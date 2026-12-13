#!/usr/bin/env bash
# One-time setup of the Linux (WSL2) training env for multi-GPU (FSDP) runs: GR00T N1.7.
# Run inside WSL Ubuntu:  bash /mnt/e/Rahul/Intuitive_Robot/scripts/vla_study/wsl_setup.sh
#
# Everything is installed inside the Ubuntu virtual disk, which lives on D:
# (D:\Intuitive Robot VLA Models\wsl_ubuntu\ext4.vhdx), so nothing lands on C:.
# - ~/miniforge3          conda (conda-forge, no Anaconda channel licence needed)
# - env "vla"             Python 3.12, same torch / transformers versions as Windows env robot_vla
# - ~/lerobot             own clone of LeRobot 0.7.0 (commit 410c095), cloned from the Windows
#                         copy; the Windows lerobot folders are only read, never changed.
set -euo pipefail

LEROBOT_COMMIT=410c095
WIN_LEROBOT=/mnt/e/Rahul/Intuitive_Robot/lerobot_latest

if [ ! -x "$HOME/miniforge3/bin/conda" ]; then
    curl -fsSL -o /tmp/miniforge.sh \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
    rm /tmp/miniforge.sh
fi
source "$HOME/miniforge3/etc/profile.d/conda.sh"

if ! conda env list | grep -q "^vla "; then
    conda create -y -n vla python=3.12 ffmpeg=7 git
fi
conda activate vla

pip install --no-input torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

if [ ! -d "$HOME/lerobot/.git" ]; then
    git clone "$WIN_LEROBOT" "$HOME/lerobot"
fi
git -C "$HOME/lerobot" checkout -q "$LEROBOT_COMMIT"

pip install --no-input -e "$HOME/lerobot[groot]" \
    "transformers==5.22.2" "diffusers==0.39.0" "accelerate==1.16.0" "torchcodec==0.17.0" "av==15.1.0"

python - <<'EOF'
import torch, lerobot, transformers, peft
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count())
print("lerobot", lerobot.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
print("nccl", torch.cuda.nccl.version())
from lerobot.policies.groot.configuration_groot import GrootConfig  # noqa: F401
print("SETUP_OK")
EOF
