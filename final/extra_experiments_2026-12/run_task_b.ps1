# Task B runner. Restartable: dagger_ppo.py skips episode keys already on disk. One log per condition.
# Usage (from E:\Capstone\bevcapstone):
#   .\final\extra_experiments_2026-12\run_task_b.ps1 -Policy ppo -Source oracle -Condition fog:1.0
#   .\final\extra_experiments_2026-12\run_task_b.ps1 -Policy ppo -Source noisy  -Condition rain:1.0 -Episodes 20
#   .\final\extra_experiments_2026-12\run_task_b.ps1 -Policy ppo -Source estimated -Condition fog:1.0   # B0 baseline
# Split across laptops with -SeedStart 32000 -Episodes 25  /  -SeedStart 32025 -Episodes 25
param(
  [ValidateSet('ppo','dagger')][string]$Policy = 'ppo',
  [ValidateSet('estimated','oracle','noisy')][string]$Source = 'oracle',
  [Parameter(Mandatory)][string]$Condition,
  [int]$SeedStart = 32000, [int]$Episodes = 50, [double]$NoiseStd = 0.1)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Py = Join-Path $Root 'venv\Scripts\python.exe'
$Est = Join-Path $Root 'final\estimator_refit_new_weather_2026-11-27\estimator_new_weather_v4.json'
$Tag = ($Condition -replace ':','').Replace('.','')
$Name = "${Policy}_${Source}_${Tag}_s${SeedStart}_n${Episodes}"
$Out = Join-Path $Root "final\extra_experiments_2026-12\task_b\$Name"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$args2 = @('-u','-m','bev_policy.dagger_ppo','evaluate','--policy',$Policy,
  '--estimator-type','v4_threshold','--sensor-weights',$Est,'--caution-source',$Source,
  '--episodes',$Episodes,'--seed-start',$SeedStart,'--max-steps',1600,'--traffic-density',0.05,
  '--conditions',$Condition,'--caution-mode','on','--yolo-model',(Join-Path $Root 'weights\yolov8n.pt'),
  '--inference-size',640,'--confidence-threshold',0.4,'--stereo-scale',1.0,'--output-dir',$Out)
if ($Policy -eq 'ppo') { $args2 += @('--checkpoint',(Join-Path $Root 'bev_policy\checkpoints\ppo_from_modelB_dagger_v4_rs001.zip')) }
if ($Source -eq 'noisy') { $args2 += @('--caution-noise-std',$NoiseStd) }
Push-Location $Root
try { & $Py @args2 2>&1 | Tee-Object -FilePath (Join-Path $Out 'run.log') -Append } finally { Pop-Location }
