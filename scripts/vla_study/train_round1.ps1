<#
VLA study, round 1: one full LeRobot training run per model, one model per GPU.

Run each model in its own VS Code terminal (Windows PowerShell), from the repo root:
    .\scripts\vla_study\train_round1.ps1 -Model evo1     # GPU 0
    .\scripts\vla_study\train_round1.ps1 -Model xvla     # GPU 1
    .\scripts\vla_study\train_round1.ps1 -Model dit      # GPU 2
Fallback for GPU 2 if Multitask DiT is not usable:
    .\scripts\vla_study\train_round1.ps1 -Model evo1 -Seed 2000 -Gpu 2

Options:
    -Gpu <n>    override the default GPU (nvidia-smi index, PCI bus order)
    -Seed <n>   default 1000 (same seed as the ACT / Diffusion / smolVLA runs)
    -Resume     continue from the newest checkpoint in outputs/train/vla_study/<model>_seed<seed>/checkpoints
    -MaxRestarts <n>  if training crashes, resume automatically from the newest checkpoint up to n times (default 3)
    -DryRun     only print the exact arguments Python would receive; trains nothing

Training runs through scripts\vla_study\lerobot_train_win.py: LeRobot marks the newest checkpoint
with a `checkpoints\last` symlink, which Windows only allows with admin rights / Developer Mode
(WinError 1314 right after the first checkpoint). The launcher uses a directory junction instead.

Environment: conda env robot_vla (clone of robot_v2, LeRobot 0.7.0 from lerobot_latest).
The robot_vla python.exe is called directly: robot_vla\Scripts\lerobot-train.exe still
points to robot_v2's Python because conda cloned the launcher as-is.

Measured in 200-step smoke tests on 11 Dec 2026 (3 runs in parallel, RTX 2080 Ti 11 GB):
    model  GPU  batch  s/step  60k steps  peak GPU mem   checkpoint (est.)  30 checkpoints
    evo1   0    8      1.40    ~24 h      8.6 GB         ~4.1 GB            ~125 GB
    xvla   1    6      0.69    ~12 h      10.6 GB (**)   ~6.0 GB            ~180 GB
    dit    2    8      0.55    ~10 h      9.1 GB (*)     ~2.5 GB            ~75 GB
    (*) includes ~1-1.7 GB used by the screens on GPU 2.
    (**) PyTorch allocates 9.1 GB, its cache reserves the rest; tight but stable (batch 8 was 10.9 GB).
Steps are limited by disk, not by the 60 h budget: a checkpoint every 2,000 steps for all three
runs needs ~380 GB (E: had 472 GB free). Do not start a second seed before checking free space.
On Windows a run that exceeds 11 GB does not crash: the driver pages to system RAM and steps
become 10-50x slower. If s/step in the log rises sharply, lower the batch size.

RTX 2080 Ti has no bf16: every model runs in float32 weights, with fp16 autocast where noted.
No Hub upload (push_to_hub=false), no experiment tracking (trackio off; LeRobot 0.7 replaced wandb with trackio).
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("evo1", "xvla", "dit")]
    [string]$Model,
    [int]$Seed = 1000,
    [int]$Gpu = -1,
    [switch]$Resume,
    [int]$MaxRestarts = 3,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
# Every $env: change and the folder change below are undone when the script ends (also after an
# error or Ctrl+C), so the terminal is clean afterwards. 14 Dec 2026: a leftover HF_LEROBOT_HOME
# made the robot app (started later in the same terminal) look for the arm's calibration in
# E:\Rahul\model and start a NEW calibration; a leftover CUDA_VISIBLE_DEVICES hides GPUs.
$EnvNames = "HF_HUB_CACHE", "HF_DATASETS_CACHE", "HF_XET_CACHE", "HF_LEROBOT_HOME", "TORCH_HOME", "HF_HUB_OFFLINE",
            "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "PYTHONUNBUFFERED"
$EnvBefore = @{}
foreach ($n in $EnvNames) { $EnvBefore[$n] = [Environment]::GetEnvironmentVariable($n, "Process") }
$LocationBefore = Get-Location
try {
Set-Location $RepoRoot

$Python = Join-Path $env:USERPROFILE "miniconda3\envs\robot_vla\python.exe"
if (-not (Test-Path $Python)) { throw "robot_vla python not found: $Python" }

# All model downloads and caches go to the "model" folder next to the repo (on E:), never to C:.
$ModelDir = Join-Path (Split-Path $RepoRoot -Parent) "model"
if (-not (Test-Path $ModelDir)) { throw "Model folder not found: $ModelDir" }
$env:HF_HUB_CACHE = Join-Path $ModelDir "huggingface\hub"            # InternVL3-1B, CLIP, bart tokenizer
$env:HF_DATASETS_CACHE = Join-Path $ModelDir "huggingface\datasets"
$env:HF_XET_CACHE = Join-Path $ModelDir "huggingface\xet"
$env:TORCH_HOME = Join-Path $ModelDir "torch"

# Same data as act_intuitive_pills_48_target_trim2: 48 episodes minus 17, 26, 39 (45 kept), image augmentation on.
$DatasetRoot = Join-Path $RepoRoot "datasets\intuitive_pills_48_target_trim2"
$Episodes = "[" + ((0..47 | Where-Object { $_ -notin 17, 26, 39 }) -join ",") + "]"

# Per-model settings. Steps/batch come from the 200-step smoke tests (3 models running in parallel).
switch ($Model) {
    "evo1" {
        # EVO-1 (InternVL3-1B, 775M params), stage 1: VLM frozen, 122M trainable.
        # Stage 2 (full finetune) does not fit 11 GB in fp32: weights+grads+Adam alone are ~12.4 GB.
        $DefaultGpu = 0; $Batch = 8; $Steps = 60000
        $PolicyArgs = @(
            "--policy.type=evo1",
            "--policy.training_stage=stage1",
            "--policy.dtype=float32",
            "--policy.use_amp=false",          # its built-in AMP is hard-wired to bf16
            "--policy.use_flash_attn=false",   # flash-attn needs Ampere+
            "--accelerator.mixed_precision=fp16"
        )
    }
    "xvla" {
        # X-VLA (879M params) from lerobot/xvla-base (local copy; Windows breaks the hub path),
        # soft-prompt mode: vision + language encoders frozen, policy transformer + soft prompts train (311M).
        # Our cameras are renamed to the names X-VLA was pretrained with; the 3rd view is an empty camera.
        $DefaultGpu = 1; $Batch = 6; $Steps = 60000
        $PolicyArgs = @(
            "--policy.path=$ModelDir\xvla-base",
            "--policy.dtype=float32",
            "--policy.action_mode=auto",
            "--policy.freeze_vision_encoder=true",
            "--policy.freeze_language_encoder=true",
            "--policy.train_policy_transformer=true",
            "--policy.train_soft_prompts=true",
            "--policy.empty_cameras=1",
            "--policy.scheduler_decay_steps=$Steps",   # base config decays over 30k steps; stretch it to the run
            '--rename_map={\"observation.images.camera1\":\"observation.images.image\",\"observation.images.camera2\":\"observation.images.image2\"}'
        )
    }
    "dit" {
        # Multitask DiT (CLIP ViT-B/16 vision + text, 249M params, 186M trainable).
        # Batch 16 does not fit (Windows spills to system RAM: ~50 s/step); batch 8 = 9.1 GB incl. the screens on GPU 2.
        $DefaultGpu = 2; $Batch = 8; $Steps = 60000
        $PolicyArgs = @(
            "--policy.type=multi_task_dit"
        )
    }
}

if ($Gpu -lt 0) { $Gpu = $DefaultGpu }
$OutDir = "outputs\train\vla_study\${Model}_seed${Seed}"

$CommonArgs = @(
    "--dataset.repo_id=local/intuitive_pills_48_target_trim2",
    "--dataset.root=$DatasetRoot",
    "--dataset.episodes=$Episodes",
    "--dataset.image_transforms.enable=true",
    "--output_dir=$OutDir",
    "--job_name=vla_study_${Model}_seed${Seed}",
    "--steps=$Steps",
    "--batch_size=$Batch",
    "--num_workers=4",
    "--seed=$Seed",
    "--save_checkpoint=true",
    "--save_freq=2000",
    "--log_freq=200",
    "--trackio.enable=false",
    "--policy.device=cuda",
    "--policy.push_to_hub=false"
)

# Newest complete numbered checkpoint (000000-style folder with model config + training state).
function Get-ResumeArgs {
    $CkptRoot = Join-Path $RepoRoot "$OutDir\checkpoints"
    if (-not (Test-Path $CkptRoot)) { return $null }
    $Latest = Get-ChildItem $CkptRoot -Directory |
        Where-Object { $_.Name -match '^\d+$' } |
        Where-Object { (Test-Path (Join-Path $_.FullName "pretrained_model\train_config.json")) -and
                       (Test-Path (Join-Path $_.FullName "training_state\training_step.json")) } |
        Sort-Object { [int]$_.Name } | Select-Object -Last 1
    if ($null -eq $Latest) { return $null }
    Write-Host "Resuming from checkpoint $($Latest.Name)"
    return @("--config_path=$(Join-Path $Latest.FullName 'pretrained_model\train_config.json')", "--resume=true")
}

if ($Resume) {
    $AllArgs = Get-ResumeArgs
    if ($null -eq $AllArgs) { throw "Nothing to resume: no complete checkpoint in $OutDir\checkpoints" }
} else {
    if (Test-Path $OutDir) { throw "$OutDir already exists. Use -Resume, or pick another -Seed. Nothing was deleted." }
    $AllArgs = $CommonArgs + $PolicyArgs
}

$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"     # GPU numbers match nvidia-smi
$env:CUDA_VISIBLE_DEVICES = "$Gpu"
$env:PYTHONUNBUFFERED = "1"

Write-Host "Model=$Model  GPU=$Gpu  seed=$Seed  batch=$Batch  steps=$Steps  out=$OutDir"
if ($DryRun) {
    & $Python -c "import sys, json; print(json.dumps(sys.argv[1:], indent=1))" @AllArgs
    exit 0
}

# Output goes straight to this terminal (no 2>&1: Windows PowerShell 5.1 turns native stderr
# lines into errors, and tqdm/logging write to stderr). Progress is also visible from the
# checkpoint folders: outputs\train\vla_study\<model>_seed<seed>\checkpoints\<step>.
$ErrorActionPreference = "Continue"
$Launcher = Join-Path $PSScriptRoot "lerobot_train_win.py"
$Restarts = 0
while ($true) {
    & $Python $Launcher @AllArgs
    $Code = $LASTEXITCODE
    if ($Code -eq 0) { Write-Host "Training finished: $OutDir"; exit 0 }
    if ($Restarts -ge $MaxRestarts) { Write-Host "Training failed (exit $Code) after $Restarts automatic restarts."; exit $Code }
    $Next = Get-ResumeArgs
    if ($null -eq $Next) { Write-Host "Training failed (exit $Code) before the first checkpoint; not restarting."; exit $Code }
    $Restarts++
    Write-Host "Training stopped with exit $Code. Automatic restart $Restarts of $MaxRestarts in 30 s (Ctrl+C to cancel)..."
    Start-Sleep -Seconds 30
    $AllArgs = $Next
}
} finally {
    foreach ($n in $EnvNames) { [Environment]::SetEnvironmentVariable($n, $EnvBefore[$n], "Process") }
    Set-Location $LocationBefore
}
