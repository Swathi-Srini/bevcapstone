# Fixed caution c = 0.5, a block of seeds, all 7 conditions. Restartable (finished episodes are skipped).
# Keeps Windows awake while it runs. Log: final\extra_experiments_2026-12\fixedc05_<seeds>.log
# Usage:  powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\run_fixedc05_part.ps1 -Seeds 32010-32049
param([Parameter(Mandatory)][string]$Seeds)
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'E:\Capstone\bevcapstone\venv\Scripts\python.exe' }   # owner's machine
$Log = Join-Path $PSScriptRoot "fixedc05_$Seeds.log"
$env:PYTHONIOENCODING = 'utf-8'
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
Set-Location $Root
"$(Get-Date -Format s) START fixed c=0.5 seeds $Seeds" | Add-Content -Path $Log -Encoding utf8
& $Py -u (Join-Path $PSScriptRoot 'run_modelB_caution.py') --mode fixed05 --seeds $Seeds 2>&1 |
    Where-Object { $_ -notmatch 'WARNING|\[INFO\]' } |
    ForEach-Object { "$_" | Add-Content -Path $Log -Encoding utf8 }
"$(Get-Date -Format s) END fixed c=0.5 seeds $Seeds exit=$LASTEXITCODE" | Add-Content -Path $Log -Encoding utf8
