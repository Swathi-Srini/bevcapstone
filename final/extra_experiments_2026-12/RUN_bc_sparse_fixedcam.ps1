# Regenerate the refit BC sparse evaluation: bc_sparse_fixedcam_5eps.pt, 7 conditions x 50 seeds (32000-32049) = 350 episodes.
# NOT STARTED. Run it only when told to. Command taken from bev_policy/BASELINE_REFIT_PROTOCOL.md (section 3), the same call that
# produced bev_policy/outputs/bc_clear_fixedcam_50seed/ (density 0.05, 1600 steps, num_scenarios 40000, detector 640, confidence 0.4,
# stereo scale 1.0, weather seed 20260829, energy model bev_rl.energy.trace_energy).
#
#   powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\RUN_bc_sparse_fixedcam.ps1
#   optional:  -Conds "clear:0.0","fog:1.0"      (subset)       -SeedStart 32000 -Episodes 50
#
# Safe to rerun: a condition whose *_n_50.json already exists is skipped.  Results of one condition are written only when its
# 50 episodes finish, so a condition stopped part-way restarts from its first seed.  Output goes to a NEW folder:
#   bev_policy\outputs\bc_sparse_fixedcam_50seed\<weather>_<level>\
param([string[]]$Conds = @("clear:0.0","fog:0.3","fog:0.6","fog:1.0","rain:0.3","rain:0.6","rain:1.0"),
      [int]$SeedStart = 32000, [int]$Episodes = 50)
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'python' }
Set-Location $Root
$env:PYTHONIOENCODING = 'utf-8'
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null     # keep Windows awake while this runs

$ckpt = 'bev_policy\checkpoints\bc_sparse_fixedcam_5eps.pt'
$want = (Get-Content 'bev_policy\checkpoints\bc_sparse_fixedcam_5eps.sha256.txt' -Raw).Trim().Split()[0].ToUpper()
$have = (Get-FileHash $ckpt -Algorithm SHA256).Hash.ToUpper()
if ($want -ne $have) { throw "checkpoint hash mismatch: expected $want got $have" }
"checkpoint sha256 $have OK  ($(& git rev-parse --short HEAD))" | Tee-Object -FilePath (Join-Path $PSScriptRoot 'bc_sparse_fixedcam.log') -Append

foreach ($cl in $Conds) {
    $w, $lv = $cl.Split(':')
    $out = "bev_policy/outputs/bc_sparse_fixedcam_50seed/${w}_${lv}"
    if (Test-Path "$out/*_n_$Episodes.json") { "skip $out (complete)" | Tee-Object -FilePath (Join-Path $PSScriptRoot 'bc_sparse_fixedcam.log') -Append; continue }
    "$(Get-Date -Format s) START $cl" | Tee-Object -FilePath (Join-Path $PSScriptRoot 'bc_sparse_fixedcam.log') -Append
    & $Py -u -m bev_policy.evaluate --checkpoint $ckpt `
        --episodes $Episodes --seed $SeedStart --num-scenarios 40000 --max-steps 1600 --traffic-density 0.05 `
        --weather $w --weather-level $lv --inference-size 640 --confidence-threshold 0.4 --stereo-scale 1.0 `
        --output-dir $out 2>&1 | Where-Object { $_ -notmatch 'WARNING|\[INFO\]' } |
        Add-Content -Path (Join-Path $PSScriptRoot 'bc_sparse_fixedcam.log') -Encoding utf8
    "$(Get-Date -Format s) END $cl exit=$LASTEXITCODE" | Tee-Object -FilePath (Join-Path $PSScriptRoot 'bc_sparse_fixedcam.log') -Append
}
# After the first condition: in its CSV, mean_front_stereo_valid_fraction must be above 0 for seeds 32001 onward (camera fix check).
