# BC sparse refit on the MAIN laptop. Resumable: rerun the same command and finished steps are skipped.
# Usage: powershell -ExecutionPolicy Bypass -File run_bcsparse_main.ps1            (steps 0-2: wait, check, collect, train)
#        powershell -ExecutionPolicy Bypass -File run_bcsparse_main.ps1 -Worker A   (evaluation worker A)
#        powershell -ExecutionPolicy Bypass -File run_bcsparse_main.ps1 -Worker B   (evaluation worker B)
param([string]$Worker = "")
$ErrorActionPreference = "Continue"
Set-Location D:\bev_Fresh\bcsparse_fixedcam
$py  = "D:\bev_Fresh\bevcapstone\venv\Scripts\python.exe"
$ck  = "bev_policy/checkpoints/bc_sparse_fixedcam_5eps.pt"
$out = "bev_policy/outputs/bc_sparse_fixedcam_50seed"
function Log($m) { "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" | Tee-Object -FilePath run_log.txt -Append }

if ($Worker -eq "") {
  # 0. wait for the caution-0 ablation (40 episode files) so the two never compete for memory
  $abl = "D:\bev_Fresh\bevcapstone_phase3_push\final\caution0_ablation_40eps_2026-12-01\episodes"
  while ($false -and (Get-ChildItem "$abl\*.json" -ErrorAction SilentlyContinue).Count -lt 40) { Start-Sleep 120 }
  Start-Sleep 60
  Log "caution-0 finished; starting. commit $(git rev-parse HEAD)"
  # 1. camera check: stop if it fails
  # 2. demonstrations (5 seeds, skip existing)
  foreach ($s in 402,403,406,408,409) {
    $d = "bev_policy/data/sparse_traffic_5eps_fixedcam"
    if (Test-Path "$d/*$s*") { Log "skip collect $s"; continue }
    $minobj = if ($s -in 402,408) { 20 } else { 0 }   # relaxed for 403, 406, 409 (rejected at 20 on 2026-12-02)
    Log "collect $s (min object frames $minobj)"
    & $py -m bev_policy.collect_demos --episodes 1 --seed $s --max-steps 800 --traffic-density 0.05 --weather clear --weather-level 0 --inference-size 640 --require-arrival --min-projected-object-frames $minobj --output-dir $d
  }
  Log ("demo files: " + ((Get-ChildItem bev_policy/data/sparse_traffic_5eps_fixedcam -Recurse -File | % Name) -join ", "))
  # 3. training (skipped if already done)
  if (-not (Test-Path $ck)) {
    Log "train"
    & $py -m bev_policy.train_bc --data-dir bev_policy/data/sparse_traffic_5eps_fixedcam --checkpoint $ck --epochs 60 --batch-size 64 --learning-rate 3e-4 --patience 10 --bev-pool-size 1 --seed 2026
  }
  (Get-FileHash $ck -Algorithm SHA256).Hash | Out-File checkpoint_sha256.txt
  Log "trained; sha256 $(Get-Content checkpoint_sha256.txt). STOP: inspect demo folder (5 seeds?) then start workers A and B."
  exit 0
}

# 4. evaluation chunks: 10 seeds per chunk, clear / fog 1.0 / rain 1.0
$groups = if ($Worker -eq "A") { 32000,32020,32040 } else { 32010,32030 }
foreach ($s in $groups) {
  foreach ($c in @(@("clear","0.0"), @("fog","1.0"), @("rain","1.0"))) {
    $o = "$out/$($c[0])_$($c[1])"
    if (Test-Path "$o/*_seed_$($s)_n_10.json") { Log "skip $o seed $s"; continue }
    Log "[$Worker] start $($c[0]) $($c[1]) seeds $s-$($s+9)"
    & $py -m bev_policy.evaluate --checkpoint $ck --episodes 10 --seed $s --num-scenarios 40000 --max-steps 1600 --traffic-density 0.05 --weather $c[0] --weather-level $c[1] --inference-size 640 --confidence-threshold 0.4 --stereo-scale 1.0 --output-dir $o
    Log "[$Worker] done  $($c[0]) $($c[1]) seeds $s-$($s+9)"
  }
}
