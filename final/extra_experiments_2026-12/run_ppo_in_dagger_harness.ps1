# PPO inside the DAgger evaluator: clear first, then rain 0.3, seeds 32000-32049. Restartable. Keeps Windows awake.
# Usage:  powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\run_ppo_in_dagger_harness.ps1
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'E:\Capstone\bevcapstone\venv\Scripts\python.exe' }
$Log = Join-Path $PSScriptRoot 'ppo_in_daggerharness.log'
$env:PYTHONIOENCODING = 'utf-8'
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null
Set-Location $Root
"$(Get-Date -Format s) START PPO in DAgger harness, clear then rain 0.3" | Add-Content -Path $Log -Encoding utf8
& $Py -u (Join-Path $PSScriptRoot 'run_ppo_in_dagger_harness.py') --conds 'clear:0.0;rain:0.3' 2>&1 |
    Where-Object { $_ -notmatch 'WARNING|\[INFO\]' } |
    ForEach-Object { "$_" | Add-Content -Path $Log -Encoding utf8 }
"$(Get-Date -Format s) END PPO in DAgger harness exit=$LASTEXITCODE" | Add-Content -Path $Log -Encoding utf8
