# No-caution baseline, fair version: camera DAgger (Model B's recipe without the caution input),
# then the same PPO, then Laptop A's evaluation share. Resumable: finished steps are skipped.
#   powershell -ExecutionPolicy Bypass -File bev_policy\run_nocaution_dagger_pipeline.ps1
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'E:\Capstone\bevcapstone\venv\Scripts\python.exe' }
$env:PYTHONDONTWRITEBYTECODE = '1'
Add-Type -Name Power -Namespace Win32 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]'0x80000001')
New-Item -ItemType Directory -Force logs_nocaution | Out-Null
$log = 'logs_nocaution\dagger_pipeline.log'
function Write-Step($text) { $line = "$(Get-Date -Format s) $text"; $line; cmd /c "echo $line >> $log" }
function Invoke-Logged($arguments) {
    cmd /c "`"$Py`" -u $arguments >> $log 2>&1"
    if ($LASTEXITCODE -ne 0) { Write-Step "STOP: failed: $arguments"; throw "failed: $arguments" }
}
function Publish-Files($paths, $message) {
    git add -f $paths
    git commit -q -m $message -m 'Co-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>'
    git pull -q --rebase origin baseline-ppo-nocaution
    git push -q origin baseline-ppo-nocaution
    if ($LASTEXITCODE -ne 0) { Write-Step "push failed: $message (push manually later)" }
}

$res = 'bev_rl/adaptive/results/camera_dagger_nocaution'
foreach ($r in 0..3) {
    if (Test-Path "$res/e2e_nocaut/iter_$r.pt") { continue }
    Write-Step "DAgger round $r of 0-3: collecting 12 episodes"
    Invoke-Logged "-m bev_rl.adaptive.camera_dagger_nocaution collect --round $r"
    Write-Step "DAgger round ${r}: training"
    Invoke-Logged "-m bev_rl.adaptive.camera_dagger_nocaution train --round $r"
}

Write-Step 'DAgger gate: 4 clear validation drives (seeds 3100-3103)'
Invoke-Logged '-m bev_rl.adaptive.camera_dagger_nocaution validate --round 3'
$val = @(Get-ChildItem "$res/e2e_nocaut/val_round3/*.json" | ForEach-Object { Get-Content $_.FullName -Raw | ConvertFrom-Json })
$ok = @($val | Where-Object { $_.outcome -eq 'success' }).Count
Write-Step "DAgger gate: $ok of $($val.Count) clear drives succeeded"
Publish-Files @("$res/FROZEN_MANIFEST.json", "$res/e2e_nocaut/*.pt", "$res/e2e_nocaut/*.json", "$res/e2e_nocaut/val_round3/*.json") "No-caution camera DAgger: checkpoints and clear validation ($ok of $($val.Count) success)"
if ($ok -eq 0) { Write-Step 'STOP: the DAgger policy cannot drive in clear weather. PPO not started.'; return }

$stem = 'bev_policy/checkpoints/ppo_nocaution_dagger_rs001'
if (-not (Test-Path "$stem.zip")) {
    if (Test-Path "${stem}_monitor.csv") { Write-Step "STOP: a partial PPO run exists (${stem}_monitor.csv); not overwriting."; return }
    $dagger = "$res/e2e_nocaut/iter_3.pt"
    Invoke-Logged "-m bev_policy.check_nocaution_init $dagger"
    Write-Step 'PPO training, 20480 steps'
    cmd /c "`"$Py`" -u -m bev_policy.dagger_ppo_nocaution train --bc-checkpoint $dagger --output $stem --timesteps 20000 --max-steps 600 --seed 20261219 --traffic-density 0.05 --train-seed-start 10000 --train-seed-count 20000 --learning-rate 1e-5 --n-steps 512 --batch-size 64 --n-epochs 2 --target-kl 0.005 --anchor-coef 10 --reward-scale 0.01 --vf-coef 0.5 --checkpoint-every 5000 --device cpu --torch-threads 2 > ${stem}_console.log 2>&1"
    if (-not (Test-Path "$stem.zip")) { Write-Step "STOP: PPO training failed; see ${stem}_console.log"; return }
}
Write-Step "PPO checkpoint SHA-256 $((Get-FileHash "$stem.zip" -Algorithm SHA256).Hash.ToLower())"
Publish-Files @("$stem.zip", "$stem.json", "${stem}_monitor.csv", "${stem}_console.log") 'PPO-noCaution (DAgger start): trained checkpoint and logs'

Write-Step 'Evaluation: clear, fog 0.6, fog 0.3, rain 0.3 (first half)'
& (Join-Path $PSScriptRoot 'run_nocaution_dagger_eval.ps1')
Write-Step 'DONE: Laptop A share finished'
