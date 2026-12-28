# Live progress view for the PPO-in-DAgger-harness run. Read-only: it only reads the log and result folders.
# Usage:  powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\watch_ppo_harness.ps1
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Log = Join-Path $PSScriptRoot 'ppo_in_daggerharness.log'
$Start = Get-Date '2026-12-22T23:32:40'
while ($true) {
    Clear-Host
    $c = @(Get-ChildItem (Join-Path $Root 'bev_policy\outputs\ppo_in_daggerharness_clear\records') -Filter *.json -ErrorAction SilentlyContinue).Count
    $r = @(Get-ChildItem (Join-Path $Root 'bev_policy\outputs\ppo_in_daggerharness_rain_0.3\records') -Filter *.json -ErrorAction SilentlyContinue).Count
    $done = $c + $r
    $el = (Get-Date) - $Start
    "PPO in DAgger evaluator   (updated $(Get-Date -Format 'HH:mm:ss'))"
    "-----------------------------------------------"
    "Clear     : $c / 50"
    "Rain 0.3  : $r / 50"
    "Total     : $done / 100   ($([int](100*$done/100))%)"
    "Running   : $([int]$el.TotalHours) h $($el.Minutes) min"
    if ($done -gt 0) {
        $left = ($el.TotalMinutes / $done) * (100 - $done)
        "Estimate  : about $([math]::Round($left/60,1)) h left (finish ~ $((Get-Date).AddMinutes($left).ToString('ddd HH:mm')))"
    }
    ""
    "Last finished episodes (outcome, steps, speed, Wh/km):"
    if (Test-Path $Log) {
        (Get-Content $Log -Encoding utf8 | Where-Object { $_ -match 'B_ppo_rs001__' } | Select-Object -Last 8) -replace '^\S+ ', '  '
    }
    ""
    "(Ctrl+C closes this view only. The run itself is in the other window.)"
    Start-Sleep 30
}
