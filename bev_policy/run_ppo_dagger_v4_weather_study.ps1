$ErrorActionPreference = 'Stop'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = Join-Path $Root 'venv\Scripts\python.exe'
$Checkpoint = Join-Path $Root 'bev_policy\checkpoints\ppo_from_modelB_dagger_v1.zip'
$Dagger = Join-Path $Root 'bev_rl\adaptive\results\camera_dagger_severity\e2e_sevB\best.pt'
$Estimator = Join-Path $Root 'final\estimator_refit_new_weather_2026-11-27\estimator_new_weather_v4.json'
$Yolo = Join-Path $Root 'weights\yolov8n.pt'
$OutputRoot = Join-Path $Root 'bev_policy\outputs\ppo_from_modelB_dagger_v1_v4_weather_study'

foreach ($Path in @($Python, $Checkpoint, $Dagger, $Estimator, $Yolo)) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Required input not found: $Path" }
}

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

function Invoke-PpoEval([string]$Mode, [string]$Conditions, [string]$Tag) {
    $Out = Join-Path $OutputRoot $Tag
    $Log = Join-Path $OutputRoot "$Tag.log"
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    Push-Location $Root
    try {
        & $Python -u -m bev_policy.dagger_ppo evaluate `
            --checkpoint $Checkpoint `
            --dagger-checkpoint $Dagger `
            --sensor-weights $Estimator --estimator-type v4_threshold `
            --episodes 50 --seed-start 32000 --max-steps 1600 `
            --traffic-density 0.05 --conditions $Conditions `
            --caution-mode $Mode --yolo-model $Yolo `
            --inference-size 640 --confidence-threshold 0.4 --stereo-scale 1.0 `
            --output-dir $Out *> $Log
        if ($LASTEXITCODE -ne 0) { throw "PPO evaluation failed ($Mode; $Conditions). See $Log" }
    }
    finally { Pop-Location }
}

Invoke-PpoEval 'on' 'paper' 'v4_caution_on_7conditions_50seeds'
Invoke-PpoEval 'off' 'fog:1.0;rain:1.0' 'v4_caution_off_heavy_fog_rain_50seeds'

Write-Output "V4 evaluation study finished. Results and logs: $OutputRoot"
