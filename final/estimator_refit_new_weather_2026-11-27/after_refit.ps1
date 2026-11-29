# Priority rule (user, 2026-11-27): Model B / refit before baselines.  Main queue is paused (workers 0) while the refit chain runs; this watcher gives it its workers back when the refit queue is finished or cannot start.
$d  = "D:\bev_Fresh\bevcapstone_phase3_push\final\estimator_refit_new_weather_2026-11-27"
$r  = "D:\bev_Fresh\bevcapstone_phase3_push\final\modelB_refit_estimator_eval_2026-11-27"
$mc = "D:\bev_Fresh\bevcapstone_phase3_push\final\expanded_weather_eval_50seeds_2026-11-23\control.json"
function Log($m) { "[$(Get-Date -Format u)] $m" | Add-Content "$d\logs\priority.log" }
Log "watcher start: main queue paused"
while ($true) {
    Start-Sleep 120
    $chain = if (Test-Path "$d\logs\chain.log") { Get-Content "$d\logs\chain.log" -Raw } else { "" }
    if ($chain -match "GATES FAILED|incomplete after retries") { '{"workers": 2, "min_free_gb": 2.0}' | Set-Content $mc -Encoding ascii; Log "refit did not start -> main queue resumed (2 workers)"; break }
    $out = if (Test-Path "$r\supervisor_refit.out") { Get-Content "$r\supervisor_refit.out" -Raw } else { "" }
    if ($out -match "QUEUE EMPTY") { '{"workers": 2, "min_free_gb": 2.0}' | Set-Content $mc -Encoding ascii; Log "refit queue finished -> main queue resumed (2 workers)"; break }
}
