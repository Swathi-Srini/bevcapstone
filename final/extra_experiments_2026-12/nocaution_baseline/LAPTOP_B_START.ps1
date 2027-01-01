# Laptop B: one command for the whole PPO-noCaution evaluation share.
#   powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\nocaution_baseline\LAPTOP_B_START.ps1
# It updates the branch, checks Python, waits for Laptop A's checkpoint, then runs
# run_nocaution_eval_B.ps1. Safe to run again: finished episodes are skipped.
#   -Python <path>   interpreter to use (default: <repo>\venv\Scripts\python.exe, else python)
#   -CheckOnly       run the checks and stop before waiting or evaluating
param([string]$Python, [switch]$CheckOnly)
$Root = Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent
Set-Location $Root
$Branch = 'baseline-ppo-nocaution'
if (-not $Python) { $Python = Join-Path $Root 'venv\Scripts\python.exe' }
if (-not (Test-Path $Python)) { $Python = 'python' }
$env:NOCAUTION_PYTHON = $Python
$env:PYTHONDONTWRITEBYTECODE = '1'

if ((git rev-parse --abbrev-ref HEAD) -ne $Branch) {
    git checkout $Branch
    if ($LASTEXITCODE -ne 0) { throw "could not check out $Branch" }
}
git pull -q --rebase origin $Branch
if ($LASTEXITCODE -ne 0) { throw 'git pull failed; commit or move your local changes first' }
if (-not (git config user.name) -or -not (git config user.email)) { throw 'Set git user.name and user.email first.' }

& $Python -c "import metadrive, torch, stable_baselines3, ultralytics, numpy, gymnasium; import bev_policy.dagger_ppo_nocaution; from importlib.metadata import version as v; print(' '.join(p + '=' + v(p) for p in ['metadrive-simulator','torch','stable_baselines3','ultralytics','numpy','gymnasium']))"
if ($LASTEXITCODE -ne 0) { throw "Python check failed with '$Python'; pass -Python <path to the project venv python.exe>" }
Write-Host 'Laptop A used: metadrive-simulator=0.4.3 torch=2.15.0 stable_baselines3=2.9.2 ultralytics=8.4.211 numpy=2.4.6 gymnasium=1.4.0'

$zip = 'bev_policy/checkpoints/ppo_nocaution_dagger_rs001.zip'
if ($CheckOnly) {
    Write-Host "Checks passed. Checkpoint present: $(Test-Path $zip)"
    return
}
while (-not (Test-Path $zip)) {
    Write-Host "$(Get-Date -Format HH:mm) checkpoint not pushed yet; checking again in 5 minutes (Ctrl+C to stop)"
    Start-Sleep -Seconds 300
    git pull -q --rebase origin $Branch
}
& (Join-Path $PSScriptRoot 'run_nocaution_eval_B.ps1')
