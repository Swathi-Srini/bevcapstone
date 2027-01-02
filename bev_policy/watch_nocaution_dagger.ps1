# Read-only progress viewer for run_nocaution_dagger_pipeline.ps1. Ctrl+C closes the viewer only.
param([int]$Every = 30, [switch]$Once)
Set-Location (Split-Path $PSScriptRoot -Parent)
$res = 'bev_rl\adaptive\results\camera_dagger_nocaution\e2e_nocaut'
$log = 'logs_nocaution\dagger_pipeline.log'
$stem = 'bev_policy\checkpoints\ppo_nocaution_dagger_rs001'
while ($true) {
    if (-not $Once) { Clear-Host }
    "No-caution DAgger + PPO   $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')   (Ctrl+C closes this viewer only)"

    "`n[1] DAgger (4 rounds of 12 episodes)"
    foreach ($r in 0..3) {
        $n = @(Get-ChildItem "$res\round$r\*.npz" -ErrorAction SilentlyContinue).Count
        "    round $r   episodes $n/12   model: $(if (Test-Path "$res\iter_$r.pt") {'trained'} else {'-'})"
    }
    $ep = Get-Content $log -ErrorAction SilentlyContinue | Select-String '"round":' | Select-Object -Last 1
    if ($ep) { $j = $ep.Line | ConvertFrom-Json; "    latest: seed $($j.seed) $($j.weather) -> $($j.outcome), $($j.steps) steps, $($j.wall_s) s" }
    $val = @(Get-ChildItem "$res\val_round3\*.json" -ErrorAction SilentlyContinue | ForEach-Object { (Get-Content $_.FullName -Raw | ConvertFrom-Json).outcome })
    "[2] gate (clear drives): $($val.Count)/4   success=$(@($val | Where-Object { $_ -eq 'success' }).Count)"

    "`n[3] PPO (20480 steps)"
    if (Test-Path "${stem}_console.log") {
        $text = Get-Content "${stem}_console.log" -ErrorAction SilentlyContinue
        foreach ($k in 'total_timesteps', 'ep_rew_mean', 'ep_len_mean', 'bc_anchor_loss') {
            $line = $text | Select-String "\|\s+$k\s+\|" | Select-Object -Last 1
            if ($line) { "    " + $line.Line.Trim() }
        }
        if (Test-Path "$stem.zip") { "    FINISHED" }
    } else { "    not started" }

    "`n[4] evaluation"
    foreach ($d in @(@('clear', 50), @('fog0.6', 50), @('fog0.3', 50), @('rain0.3_a', 25), @('rain0.3_b', 25), @('rain0.6', 50))) {
        $o = @(Get-ChildItem "bev_policy\outputs\ppo_nocaution_dagger_rs001_$($d[0])\episodes\*.json" -ErrorAction SilentlyContinue |
               ForEach-Object { (Get-Content $_.FullName -Raw | ConvertFrom-Json).metrics.outcome })
        $counts = foreach ($k in 'success', 'crash', 'off_road', 'timeout') { "$k=$(@($o | Where-Object { $_ -eq $k }).Count)" }
        "    {0,-10} {1,3}/{2}   {3}" -f $d[0], $o.Count, $d[1], ($counts -join '  ')
    }

    "`n[log]"
    Get-Content $log -ErrorAction SilentlyContinue | Select-String '^\d{4}-\d\d-\d\dT' | Select-Object -Last 4 | ForEach-Object { "    " + $_.Line }
    if ($Once) { break }
    Start-Sleep -Seconds $Every
}
