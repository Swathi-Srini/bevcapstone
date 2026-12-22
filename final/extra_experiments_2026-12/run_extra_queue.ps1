# Sequential queue for the extra experiments (one simulator process at a time: the machine has 16 GB RAM).
# Restartable: every runner skips seeds already on disk. Keeps Windows awake while it runs.
# Usage (any directory):  powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\run_extra_queue.ps1
$ErrorActionPreference = 'Continue'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'E:\Capstone\bevcapstone\venv\Scripts\python.exe' }
$Log = Join-Path $PSScriptRoot 'queue.log'
$env:PYTHONIOENCODING = 'utf-8'
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]'0x80000001') | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

function Invoke-Step($Name, $Script, $StepArgs) {
    "$(Get-Date -Format s) START $Name" | Tee-Object -FilePath $Log -Append
    & $Py -u (Join-Path $PSScriptRoot $Script) @StepArgs 2>&1 |
        Where-Object { $_ -notmatch 'WARNING|\[INFO\]' } |
        ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append
    "$(Get-Date -Format s) END $Name exit=$LASTEXITCODE" | Tee-Object -FilePath $Log -Append
}

Set-Location $Root
Invoke-Step 'exp2 IDM no cap' 'idm_baseline.py' @('--variant', 'nocap')
Invoke-Step 'exp2 IDM capped' 'idm_baseline.py' @('--variant', 'capped')
Invoke-Step 'exp3 oracle rain 0.3' 'run_modelB_caution.py' @('--mode', 'oracle', '--conds', 'rain:0.3')
Invoke-Step 'exp1 fixed c=0.5' 'run_modelB_caution.py' @('--mode', 'fixed05')
