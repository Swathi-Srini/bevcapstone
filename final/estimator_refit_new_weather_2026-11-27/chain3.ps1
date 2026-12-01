# Attempt-3 chain (2026-11-27): wait for in-flight episodes -> collect 8 FRESH held-out scenes (8500-8507) -> ONE fit (original recipe, 44 development scenes) -> gates with the tau rule -> (only if ALL pass) write pins; the controller then runs the B_refit3 queue first.
$root = "D:\bev_Fresh\bevcapstone_phase3_push"; $d = "$root\final\estimator_refit_new_weather_2026-11-27"; $py = "D:\bev_Fresh\bevcapstone\venv\Scripts\python.exe"
Set-Location $root; $env:PYTHONUNBUFFERED = "1"; $env:SDL_VIDEODRIVER = "dummy"
function Log($m) { "[$(Get-Date -Format u)] $m" | Add-Content "$d\logs\chain3.log" }
function Busy { @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_eval' -and $_.CommandLine -match 'python' }).Count -gt 0 }
Log "chain3 start"
Start-Sleep 200   # the controller (every 120 s) sets all queues to 0 workers after seeing this line
while (Busy) { Start-Sleep 15 }
$ok = $false
for ($try = 1; $try -le 6; $try++) {
    $have = @(Get-ChildItem "$d\features_heldout3\s*.npz" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike "*.tmp.npz" }).Count
    if ($have -ge 8) { Log "features_heldout3 complete ($have scenes)"; $ok = $true; break }
    while (Busy) { Start-Sleep 15 }
    Log "collect features_heldout3 attempt $try (have $have/8)"
    & $py "final/estimator_refit_new_weather_2026-11-27/collect_features.py" --seeds "8500-8507" --stride 2 --out "final/estimator_refit_new_weather_2026-11-27/features_heldout3" *>> "$d\logs\collect_heldout3.log"
    Log "collector exit code $LASTEXITCODE"; Start-Sleep 20
}
if (-not $ok) { Log "incomplete after retries"; exit 1 }
if (-not (Test-Path "$d\estimator_new_weather_v3.json")) { & $py "final/estimator_refit_new_weather_2026-11-27/fit_and_eval3.py" fit *>> "$d\logs\fit_and_eval3.log" }
& $py "final/estimator_refit_new_weather_2026-11-27/fit_and_eval3.py" eval *>> "$d\logs\fit_and_eval3.log"
$rep = Get-Content "$d\heldout_report_attempt3.json" -Raw | ConvertFrom-Json
Log "gates: G1=$($rep.gates_new_estimator.G1) G2=$($rep.gates_new_estimator.G2) G3=$($rep.gates_new_estimator.G3) ALL_PASS=$($rep.gates_new_estimator.ALL_PASS)"
if (-not $rep.gates_new_estimator.ALL_PASS) { Log "GATES FAILED (attempt 3): refit3 evaluation NOT started. Report to the user."; exit 2 }
& $py -I -c "import hashlib,json;f=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest();b='bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt';e='final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v3.json';json.dump({b:f(b),e:f(e)},open('final/estimator_refit_new_weather_2026-11-27/checkpoint_sha256_refit3.json','w'),indent=1)"
Log "gates passed; pin file written"
