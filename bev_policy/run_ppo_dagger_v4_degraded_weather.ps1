$ErrorActionPreference = 'Stop'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $Root

$Python = Join-Path $Root 'venv\Scripts\python.exe'
$Checkpoint = Join-Path $Root 'bev_policy\checkpoints\ppo_from_modelB_dagger_v1.zip'
$Dagger = Join-Path $Root 'bev_rl\adaptive\results\camera_dagger_severity\e2e_sevB\best.pt'
$Estimator = Join-Path $Root 'final\estimator_refit_new_weather_2026-11-27\estimator_new_weather_v4.json'
$Yolo = Join-Path $Root 'weights\yolov8n.pt'
$Output = Join-Path $Root 'bev_policy\outputs\ppo_from_modelB_dagger_v1_v4_fog_rain_50seed'
$Log = Join-Path $Output 'evaluation.log'
$ExpectedEstimatorSha256 = '4d61d82dc0344f615b8f7c9eb3e47e389382571193465df6caf7f363b83b2435'

foreach ($Path in @($Python, $Checkpoint, $Dagger, $Estimator, $Yolo)) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Required input not found: $Path" }
}
$ActualEstimatorSha256 = (Get-FileHash -LiteralPath $Estimator -Algorithm SHA256).Hash.ToLowerInvariant()
if ($ActualEstimatorSha256 -ne $ExpectedEstimatorSha256) {
    throw "Refusing evaluation: v4 estimator SHA-256 mismatch. Expected $ExpectedEstimatorSha256, got $ActualEstimatorSha256"
}

New-Item -ItemType Directory -Force -Path $Output | Out-Null
$Conditions = 'fog:0.3;fog:0.6;fog:1.0;rain:0.3;rain:0.6;rain:1.0'

$PreviousErrorActionPreference = $ErrorActionPreference
try {
    # PowerShell can classify native stderr (MetaDrive's [INFO] lines) as
    # NativeCommandError. Keep those lines visible and logged, then check the
    # Python process's real exit code below.
    $ErrorActionPreference = 'Continue'
    & $Python -u -m bev_policy.dagger_ppo evaluate `
        --checkpoint $Checkpoint `
        --dagger-checkpoint $Dagger `
        --sensor-weights $Estimator --estimator-type v4_threshold `
        --episodes 50 --seed-start 32000 --max-steps 1600 `
        --traffic-density 0.05 --conditions $Conditions `
        --caution-mode on --yolo-model $Yolo `
        --inference-size 640 --confidence-threshold 0.4 --stereo-scale 1.0 `
        --output-dir $Output 2>&1 |
        ForEach-Object { $_.ToString() } |
        Tee-Object -FilePath $Log -Append
    $PythonExitCode = $LASTEXITCODE
}
finally {
    $ErrorActionPreference = $PreviousErrorActionPreference
}

if ($PythonExitCode -ne 0) { throw "Evaluation failed with Python exit code $PythonExitCode. Inspect $Log" }
Write-Output "Evaluation finished. Per-episode CSV, JSON, summary, manifest, and terminal log: $Output"
