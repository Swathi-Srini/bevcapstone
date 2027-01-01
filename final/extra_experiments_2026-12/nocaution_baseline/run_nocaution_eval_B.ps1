# Laptop B's evaluation share; each condition is committed and pushed when it finishes.
# Run from a checkout of baseline-ppo-nocaution after the checkpoint has been pushed:
#   powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\nocaution_baseline\LAPTOP_B_START.ps1
# Finished episodes are skipped if you run this again.
$Root = Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent
Set-Location $Root
$Py = if ($env:NOCAUTION_PYTHON) { $env:NOCAUTION_PYTHON } else { Join-Path $Root 'venv\Scripts\python.exe' }
if (-not (Test-Path $Py)) { $Py = 'python' }
$env:PYTHONDONTWRITEBYTECODE = '1'
Add-Type -Name Power -Namespace Win32 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]'0x80000001')

git pull -q --rebase origin baseline-ppo-nocaution
if ($LASTEXITCODE -ne 0) { throw 'git pull failed; fix it before evaluating' }
$zip = 'bev_policy/checkpoints/ppo_nocaution_dagger_rs001.zip'
$meta = 'bev_policy/checkpoints/ppo_nocaution_dagger_rs001.json'
if (-not (Test-Path $zip) -or -not (Test-Path $meta)) { throw 'Checkpoint not pushed yet by Laptop A.' }
$want = (Get-Content $meta -Raw | ConvertFrom-Json).checkpoint_sha256
$have = (Get-FileHash $zip -Algorithm SHA256).Hash
if ($have -ne $want) { throw "Checkpoint SHA-256 mismatch: file $have, json $want" }
Write-Host "Checkpoint SHA-256 $($have.ToLower())"

$runs = @(@('fog:1.0', 'fog1.0', 32000, 50), @('rain:1.0', 'rain1.0', 32000, 50), @('rain:0.6', 'rain0.6', 32000, 50), @('rain:0.3', 'rain0.3_b', 32025, 25))
foreach ($r in $runs) {
    $out = "bev_policy/outputs/ppo_nocaution_dagger_rs001_$($r[1])"
    New-Item -ItemType Directory -Force $out | Out-Null
    Write-Host "Evaluating $($r[0]) -> $out (log: $out/evaluation.log)"
    cmd /c "`"$Py`" -u -m bev_policy.dagger_ppo_nocaution evaluate --checkpoint $zip --conditions $($r[0]) --seed-start $($r[2]) --episodes $($r[3]) --max-steps 1600 --traffic-density 0.05 --output-dir $out --device cpu --torch-threads 2 >> $out/evaluation.log 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "evaluation $($r[0]) failed; see $out/evaluation.log" }
    git add -f $out
    git commit -q -m "PPO-noCaution (DAgger start) results: $($r[0]), $($r[3]) episodes from seed $($r[2])"
    git pull -q --rebase origin baseline-ppo-nocaution
    git push -q origin baseline-ppo-nocaution
    if ($LASTEXITCODE -ne 0) { Write-Warning "push failed after $($r[0]); run: git pull --rebase; git push" }
}
