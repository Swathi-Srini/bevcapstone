# Read-only progress viewer. Open a second terminal and run:
#   powershell -ExecutionPolicy Bypass -File E:\Capstone\bevcapstone_nocaution\bev_policy\watch_nocaution.ps1
param([int]$Every = 30)
Set-Location (Split-Path $PSScriptRoot -Parent)
$ck = 'bev_policy\checkpoints'
while ($true) {
    Clear-Host
    "PPO-noCaution progress  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  (Ctrl+C closes this viewer only)"

    "`n[1] demos (5 clear episodes)"
    $demos = @(Get-ChildItem bev_policy\data\clear_5eps_camerabev\seed_*.npz -ErrorAction SilentlyContinue)
    "    $($demos.Count)/5 saved"
    "[2] BC checkpoint: $(if (Test-Path $ck\bc_clear_camerabev_5eps.pt) {'done'} else {'not yet'})"

    "`n[3] PPO training (20480 steps)"
    $log = "$ck\ppo_nocaution_rs001_console.log"
    if (Test-Path $log) {
        $text = Get-Content $log -ErrorAction SilentlyContinue
        foreach ($k in 'total_timesteps', 'time_elapsed', 'ep_rew_mean', 'ep_len_mean', 'bc_anchor_loss', 'approx_kl') {
            $line = $text | Select-String "\|\s+$k\s+\|" | Select-Object -Last 1
            if ($line) { "    " + $line.Line.Trim() }
        }
        $steps = $text | Select-String '\|\s+total_timesteps\s+\|\s+(\d+)' | Select-Object -Last 1
        $secs = $text | Select-String '\|\s+time_elapsed\s+\|\s+(\d+)' | Select-Object -Last 1
        if ($steps -and $secs) {
            $n = [double]$steps.Matches[0].Groups[1].Value
            $t = [double]$secs.Matches[0].Groups[1].Value
            "    {0:P0} done, about {1:N1} h left" -f ($n / 20480), (($t / $n) * (20480 - $n) / 3600)
        } else { "    first update (512 steps) not finished yet" }
        if (Test-Path "$ck\ppo_nocaution_rs001.zip") { "    FINISHED: checkpoint saved" }
        $err = $text | Select-String 'Traceback|Error:' | Select-Object -Last 1
        if ($err) { "    ERROR in log: $($err.Line.Trim())" }
    } else { "    not started" }

    "`n[4] evaluation (episodes finished)"
    foreach ($d in @(@('clear', 50), @('fog0.6', 50), @('fog0.3', 50), @('rain0.3_a', 25))) {
        $eps = @(Get-ChildItem "bev_policy\outputs\ppo_nocaution_rs001_$($d[0])\episodes\*.json" -ErrorAction SilentlyContinue |
                 Sort-Object LastWriteTime | ForEach-Object { (Get-Content $_.FullName -Raw | ConvertFrom-Json).metrics })
        $counts = foreach ($o in 'success', 'crash', 'off_road', 'timeout') { "$o=$(@($eps | Where-Object { $_.outcome -eq $o }).Count)" }
        "    {0,-10} {1,3}/{2}   {3}" -f $d[0], $eps.Count, $d[1], ($counts -join '  ')
        if ($eps.Count) { $last = $eps[-1] }
    }
    if ($last) { "    latest: $($last.weather) seed $($last.seed) -> $($last.outcome) after $($last.steps) steps" }
    Start-Sleep -Seconds $Every
}
