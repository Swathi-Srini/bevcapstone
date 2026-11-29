# Attempt-2 chain (2026-11-27): collect 12 new fit scenes + 8 fresh held-out scenes -> ONE fit -> gates -> (only if ALL pass) write pins; the controller then launches the refit2 queue.
$root = "D:\bev_Fresh\bevcapstone_phase3_push"; $d = "$root\final\estimator_refit_new_weather_2026-11-27"; $py = "D:\bev_Fresh\bevcapstone\venv\Scripts\python.exe"
Set-Location $root; $env:PYTHONUNBUFFERED = "1"; $env:SDL_VIDEODRIVER = "dummy"
function Log($m) { "[$(Get-Date -Format u)] $m" | Add-Content "$d\logs\chain2.log" }
function Busy { @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_eval' -and $_.CommandLine -match 'python' }).Count -gt 0 }
function Collect($seeds, $stride, $folder, $expected, $logname) {
    for ($try = 1; $try -le 8; $try++) {
        $have = @(Get-ChildItem "$d\$folder\s*.npz" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike "*.tmp.npz" }).Count
        if ($have -ge $expected) { Log "$folder complete ($have scenes)"; return $true }
        while (Busy) { Start-Sleep 20 }
        Log "collect $folder attempt $try (have $have/$expected)"
        & $py "final/estimator_refit_new_weather_2026-11-27/collect_features.py" --seeds $seeds --stride $stride --out "final/estimator_refit_new_weather_2026-11-27/$folder" *>> "$d\logs\$logname"
        Log "collector exit code $LASTEXITCODE"; Start-Sleep 30
    }
    return $false
}
Log "chain2 start"
if (-not (Collect "8400-8411" 5 "features_fit2" 12 "collect_fit2.log")) { Log "incomplete after retries"; exit 1 }
if (-not (Collect "8300-8307" 2 "features_heldout2" 8 "collect_heldout2.log")) { Log "incomplete after retries"; exit 1 }
if (-not (Test-Path "$d\estimator_new_weather_v2.json")) { & $py "final/estimator_refit_new_weather_2026-11-27/fit_and_eval2.py" fit *>> "$d\logs\fit_and_eval2.log" }
& $py "final/estimator_refit_new_weather_2026-11-27/fit_and_eval2.py" eval *>> "$d\logs\fit_and_eval2.log"
$rep = Get-Content "$d\heldout_report_attempt2.json" -Raw | ConvertFrom-Json
Log "gates: G1=$($rep.gates_new_estimator.G1) G2=$($rep.gates_new_estimator.G2) G3=$($rep.gates_new_estimator.G3) ALL_PASS=$($rep.gates_new_estimator.ALL_PASS)"
if (-not $rep.gates_new_estimator.ALL_PASS) { Log "GATES FAILED (attempt 2): refit2 evaluation NOT started. Report to the user."; exit 2 }
& $py -I -c "import hashlib,json;f=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest();b='bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt';e='final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v2.json';json.dump({b:f(b),e:f(e)},open('final/estimator_refit_new_weather_2026-11-27/checkpoint_sha256_refit2.json','w'),indent=1)"
Log "gates passed; pin file written"
