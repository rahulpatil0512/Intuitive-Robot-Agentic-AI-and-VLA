<#
VLA study, round 2 (Windows, one GPU): VLA-JEPA fine-tuned from lerobot/VLA-JEPA-Pretrain.

Run in a VS Code terminal (Windows PowerShell) from the repo root:
    .\scripts\vla_study\train_round2_vla_jepa.ps1            # GPU 2
    .\scripts\vla_study\train_round2_vla_jepa.ps1 -Resume    # continue after a stop
Options: -Gpu <n>, -Seed <n> (default 1000), -Resume, -MaxRestarts <n> (default 3), -DryRun

Setup (measured 13 Dec 2026, RTX 2080 Ti 11 GB):
- Qwen3-VL-2B backbone frozen and stored in fp16 (`freeze_qwen=true`, `dtype=float16`); this also
  switches off the V-JEPA2 world model (LeRobot does that automatically: no gradient reaches it).
  The DiT action head (155M params) trains in float32. 2.28B params in total.
- The checkpoint was pretrained on DROID with a 7-dim action and no state: our 6-dim action and
  12-dim state get freshly initialised input/output layers (`reinit_modules`), cameras are renamed
  to the checkpoint's names.
- Smoke test batch 8: 0.62 s/step, 10.4 GB on GPU 2 incl. ~1.5 GB for the screens / AnyDesk.
  Batch 6 is used for margin. 60k steps ~ 9-10 h. Checkpoint ~6 GB, every 2,000 steps ~180 GB.
- Outputs: D:\Intuitive Robot VLA Models\outputs\vla_jepa_seed<seed>
- Models are read from the cache in E:\Rahul\model (offline), nothing is downloaded to C:.
#>
param(
    [int]$Seed = 1000,
    [int]$Gpu = 2,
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

$ModelDir = Join-Path (Split-Path $RepoRoot -Parent) "model"
$env:HF_HUB_CACHE = Join-Path $ModelDir "huggingface\hub"
$env:HF_DATASETS_CACHE = Join-Path $ModelDir "huggingface\datasets"
$env:HF_XET_CACHE = Join-Path $ModelDir "huggingface\xet"
$env:TORCH_HOME = Join-Path $ModelDir "torch"
$env:HF_HUB_OFFLINE = "1"                 # everything needed is already in the cache

$Snap = Get-ChildItem (Join-Path $env:HF_HUB_CACHE "models--lerobot--VLA-JEPA-Pretrain\snapshots") -Directory | Select-Object -First 1
if ($null -eq $Snap) { throw "lerobot/VLA-JEPA-Pretrain not found in $env:HF_HUB_CACHE" }

$OutRoot = "D:\Intuitive Robot VLA Models\outputs"
if (-not (Test-Path $OutRoot)) { New-Item -ItemType Directory -Force $OutRoot | Out-Null }
$OutDir = Join-Path $OutRoot "vla_jepa_seed$Seed"

$Steps = 60000; $Batch = 6
$DatasetRoot = Join-Path $RepoRoot "datasets\intuitive_pills_48_target_trim2"
$Episodes = "[" + ((0..47 | Where-Object { $_ -notin 17, 26, 39 }) -join ",") + "]"

$TrainArgs = @(
    "--dataset.repo_id=local/intuitive_pills_48_target_trim2",
    "--dataset.root=$DatasetRoot",
    "--dataset.episodes=$Episodes",
    "--dataset.image_transforms.enable=true",
    "--output_dir=$OutDir",
    "--job_name=vla_study_vla_jepa_seed$Seed",
    "--steps=$Steps",
    "--batch_size=$Batch",
    "--num_workers=4",
    "--seed=$Seed",
    "--save_checkpoint=true",
    "--save_freq=2000",
    "--log_freq=200",
    "--trackio.enable=false",
    "--policy.device=cuda",
    "--policy.push_to_hub=false",
    "--policy.path=$($Snap.FullName)",
    "--policy.dtype=float16",
    "--policy.freeze_qwen=true",
    "--policy.scheduler_decay_steps=$Steps",
    '--policy.reinit_modules=[\"model.action_model.action_encoder\",\"model.action_model.action_decoder\",\"model.action_model.state_encoder\"]',
    '--rename_map={\"observation.images.camera1\":\"observation.images.exterior_1_left\",\"observation.images.camera2\":\"observation.images.exterior_2_left\"}'
)

function Get-ResumeArgs {
    $CkptRoot = Join-Path $OutDir "checkpoints"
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
    $AllArgs = $TrainArgs
}

$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "$Gpu"
$env:PYTHONUNBUFFERED = "1"

Write-Host "Model=vla_jepa  GPU=$Gpu  seed=$Seed  batch=$Batch  steps=$Steps  out=$OutDir"
if ($DryRun) {
    & $Python -c "import sys, json; print(json.dumps(sys.argv[1:], indent=1))" @AllArgs
    exit 0
}

# Same launcher as round 1: replaces LeRobot's `checkpoints\last` symlink (needs admin on Windows) with a junction.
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
