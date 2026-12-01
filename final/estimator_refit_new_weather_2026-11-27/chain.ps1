# Refit chain (2026-11-27): collect features -> ONE fit -> held-out report -> (only if all pre-registered gates pass) start the Model B (refit estimator) evaluation queue.
# Safe to re-run: collection skips finished scenes; the fit refuses to overwrite; the queue resumes.
$root = "D:\bev_Fresh\bevcapstone_phase3_push"; $d = "$root\final\estimator_refit_new_weather_2026-11-27"; $py = "D:\bev_Fresh\bevcapstone\venv\Scripts\python.exe"
Set-Location $root; $env:PYTHONUNBUFFERED = "1"; $env:SDL_VIDEODRIVER = "dummy"
function Log($m) { "[$(Get-Date -Format u)] $m" | Add-Content "$d\logs\chain.log" }
function FreeGB { (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB }
function Collect($seeds, $stride, $folder, $expected, $logname) {
    for ($try = 1; $try -le 8; $try++) {
        $have = (Get-ChildItem "$d\$folder\s*.npz" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike "*.tmp.npz" }).Count
        if ($have -ge $expected) { Log "$folder complete ($have scenes)"; return $true }
        while ((FreeGB) -lt 3.6) { Start-Sleep 30 }
        Log "collect $folder attempt $try (have $have/$expected, free $([math]::Round((FreeGB),1)) GB)"
        & $py "final/estimator_refit_new_weather_2026-11-27/collect_features.py" --seeds $seeds --stride $stride --out "final/estimator_refit_new_weather_2026-11-27/$folder" *>> "$d\logs\$logname"
        Log "collector exit code $LASTEXITCODE"; Start-Sleep 60
    }
    return $false
}
Log "chain start"
if (-not (Collect "8100-8123" 5 "features_fit" 24 "collect_fit.log")) { Log "FIT collection incomplete after retries; stopping"; exit 1 }
if (-not (Collect "8200-8207" 2 "features_heldout" 8 "collect_heldout.log")) { Log "HELD-OUT collection incomplete after retries; stopping"; exit 1 }
if (-not (Test-Path "$d\estimator_new_weather.json")) { & $py "final/estimator_refit_new_weather_2026-11-27/fit_and_eval.py" fit *>> "$d\logs\fit_and_eval.log" }
& $py "final/estimator_refit_new_weather_2026-11-27/fit_and_eval.py" eval *>> "$d\logs\fit_and_eval.log"
$rep = Get-Content "$d\heldout_report.json" -Raw | ConvertFrom-Json
Log "gates: G1=$($rep.gates_new_estimator.G1) G2=$($rep.gates_new_estimator.G2) G3=$($rep.gates_new_estimator.G3) ALL_PASS=$($rep.gates_new_estimator.ALL_PASS)"
if (-not $rep.gates_new_estimator.ALL_PASS) { Log "GATES FAILED: the Model B (refit) evaluation is NOT started (pre-registered decision rule). Report to the user."; exit 2 }
& $py -I -c "import hashlib,json;f=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest();b='bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt';e='final/estimator_refit_new_weather_2026-11-27/estimator_new_weather.json';json.dump({b:f(b),e:f(e)},open('final/estimator_refit_new_weather_2026-11-27/checkpoint_sha256_refit.json','w'),indent=1)"
Log "gates passed; pin file written; starting the refit evaluation queue"
$env:EVAL_PROFILE = "refit"
Start-Process -FilePath $py -ArgumentList "final/expanded_weather_eval_50seeds_2026-11-23/infra/eval_queue.py", "--workers", "1" -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput "$root\final\modelB_refit_estimator_eval_2026-11-27\supervisor_refit.out" -RedirectStandardError "$root\final\modelB_refit_estimator_eval_2026-11-27\supervisor_refit.err"
Log "refit queue launched"
