# PPO-noCaution training (recipe of ppo_from_modelB_dagger_v4_rs001, no caution input).
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File bev_policy\run_nocaution_train.ps1
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'E:\Capstone\bevcapstone\venv\Scripts\python.exe' }
if (-not (Test-Path $Py)) { $Py = 'python' }
$env:PYTHONDONTWRITEBYTECODE = '1'

# Stop Windows sleeping while this process runs (released automatically on exit).
Add-Type -Name Power -Namespace Win32 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]'0x80000001')

$log = 'bev_policy\checkpoints\ppo_nocaution_rs001_console.log'
if (Test-Path $log) { throw "$log exists; refusing to overwrite" }

$cmd = "`"$Py`" -u -m bev_policy.dagger_ppo_nocaution train " +
       "--bc-checkpoint bev_policy/checkpoints/bc_clear_camerabev_5eps.pt " +
       "--output bev_policy/checkpoints/ppo_nocaution_rs001 " +
       "--timesteps 20000 --max-steps 600 --seed 20261219 --traffic-density 0.05 " +
       "--train-seed-start 10000 --train-seed-count 20000 --learning-rate 1e-5 --n-steps 512 " +
       "--batch-size 64 --n-epochs 2 --target-kl 0.005 --anchor-coef 10 --reward-scale 0.01 " +
       "--vf-coef 0.5 --checkpoint-every 5000 --device cpu --torch-threads 2"
cmd /c "$cmd > $log 2>&1"
"train exit code $LASTEXITCODE"
exit $LASTEXITCODE
