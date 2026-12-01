# Attempt-4 chain (2026-11-27): wait for in-flight episodes -> collect 8 FRESH held-out scenes (8600-8607, stride 3) -> ONE fit on 60 scenes -> gates -> pass: pins for v4 (the 50-seed run uses B_refit4)
#                                                                                                             -> fail: PRE-REGISTERED FALLBACK (PREREGISTRATION_attempt4.md): pins for v3 and the 50-seed run uses attempt 3 (B_refit3), labelled gates-failed.
$root = "D:\bev_Fresh\bevcapstone_phase3_push"; $d = "$root\final\estimator_refit_new_weather_2026-11-27"; $py = "D:\bev_Fresh\bevcapstone\venv\Scripts\python.exe"
Set-Location $root; $env:PYTHONUNBUFFERED = "1"; $env:SDL_VIDEODRIVER = "dummy"
function Log($m) { "[$(Get-Date -Format u)] $m" | Add-Content "$d\logs\chain4.log" }
function Busy { @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_eval' -and $_.CommandLine -match 'python' }).Count -gt 0 }
Log "chain4 start"
Start-Sleep 200
while (Busy) { Start-Sleep 15 }
$ok = $false
for ($try = 1; $try -le 6; $try++) {
    $have = @(Get-ChildItem "$d\features_heldout4\s*.npz" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike "*.tmp.npz" }).Count
    if ($have -ge 8) { Log "features_heldout4 complete ($have scenes)"; $ok = $true; break }
    while (Busy) { Start-Sleep 15 }
    Log "collect features_heldout4 attempt $try (have $have/8)"
    & $py "final/estimator_refit_new_weather_2026-11-27/collect_features.py" --seeds "8600-8607" --stride 3 --out "final/estimator_refit_new_weather_2026-11-27/features_heldout4" *>> "$d\logs\collect_heldout4.log"
    Log "collector exit code $LASTEXITCODE"; Start-Sleep 20
}
if (-not $ok) { Log "incomplete after retries"; exit 1 }
if (-not (Test-Path "$d\estimator_new_weather_v4.json")) { & $py "final/estimator_refit_new_weather_2026-11-27/fit_and_eval4.py" fit *>> "$d\logs\fit_and_eval4.log" }
& $py "final/estimator_refit_new_weather_2026-11-27/fit_and_eval4.py" eval *>> "$d\logs\fit_and_eval4.log"
$rep = Get-Content "$d\heldout_report_attempt4.json" -Raw | ConvertFrom-Json
Log "gates: G1=$($rep.gates_new_estimator.G1) G2=$($rep.gates_new_estimator.G2) G3=$($rep.gates_new_estimator.G3) ALL_PASS=$($rep.gates_new_estimator.ALL_PASS)"
$pin = "import hashlib,json,sys;f=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest();b='bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt';e=sys.argv[1];json.dump({b:f(b),e:f(e)},open(sys.argv[2],'w'),indent=1)"
if ($rep.gates_new_estimator.ALL_PASS) {
    & $py -I -c $pin "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json" "final/estimator_refit_new_weather_2026-11-27/checkpoint_sha256_refit4.json"
    Log "gates passed; pin file written (attempt 4: the 50-seed run uses B_refit4)"
} else {
    & $py -I -c $pin "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v3.json" "final/estimator_refit_new_weather_2026-11-27/checkpoint_sha256_refit3.json"
    Log "GATES FAILED (attempt 4): pre-registered fallback, the 50-seed run uses attempt 3 (B_refit3), labelled gates-failed"
}
