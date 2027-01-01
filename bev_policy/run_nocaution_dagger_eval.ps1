# Laptop A's evaluation share, in order; each condition is committed and pushed when it finishes.
# Finished episodes are skipped if you run this again.
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'E:\Capstone\bevcapstone\venv\Scripts\python.exe' }
if (-not (Test-Path $Py)) { $Py = 'python' }
$env:PYTHONDONTWRITEBYTECODE = '1'
Add-Type -Name Power -Namespace Win32 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]'0x80000001')

$runs = @(@('clear:0', 'clear', 50), @('fog:0.6', 'fog0.6', 50), @('fog:0.3', 'fog0.3', 50), @('rain:0.3', 'rain0.3_a', 25))
foreach ($r in $runs) {
    $out = "bev_policy/outputs/ppo_nocaution_dagger_rs001_$($r[1])"
    New-Item -ItemType Directory -Force $out | Out-Null
    cmd /c "`"$Py`" -u -m bev_policy.dagger_ppo_nocaution evaluate --checkpoint bev_policy/checkpoints/ppo_nocaution_dagger_rs001.zip --conditions $($r[0]) --seed-start 32000 --episodes $($r[2]) --max-steps 1600 --traffic-density 0.05 --output-dir $out --device cpu --torch-threads 2 >> $out/evaluation.log 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "evaluation $($r[0]) failed; see $out/evaluation.log" }
    git add -f $out
    git commit -q -m "PPO-noCaution (DAgger start) results: $($r[0]), $($r[2]) episodes from seed 32000" -m "Co-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>"
    git pull -q --rebase origin baseline-ppo-nocaution   # Laptop B pushes to the same branch
    git push -q origin baseline-ppo-nocaution
    if ($LASTEXITCODE -ne 0) { Write-Warning "push failed after $($r[0]); push manually" }
}
