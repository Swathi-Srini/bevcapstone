# Extra conditions (fog 0.3/0.6, rain 0.3/0.6) for BC sparse. Starts when the original worker of the same name has exited.
# Chunks are claimed atomically (mkdir), so two workers never run the same chunk. Order: seed chunk first, then condition.
param([string]$Worker)
Set-Location D:\bev_Fresh\bcsparse_fixedcam
$py="D:\bev_Fresh\bevcapstone\venv\Scripts\python.exe"; $ck="bev_policy/checkpoints/bc_sparse_fixedcam_5eps.pt"; $out="bev_policy/outputs/bc_sparse_fixedcam_50seed"
function Log($m) { "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" | Tee-Object -FilePath run_log.txt -Append }
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | ? { $_.CommandLine -like '*run_bcsparse_main.ps1*' -and $_.CommandLine -like "*-Worker $Worker*" }) { Start-Sleep 60 }
New-Item -ItemType Directory -Force claims | Out-Null
foreach ($s in 32000,32010,32020,32030,32040) {
  foreach ($c in @(@("fog","0.3"), @("fog","0.6"), @("rain","0.3"), @("rain","0.6"))) {
    $o = "$out/$($c[0])_$($c[1])"
    if (Test-Path "$o/*_seed_$($s)_n_10.json") { continue }
    try { New-Item -ItemType Directory "claims/$($c[0])_$($c[1])_$s" -ErrorAction Stop | Out-Null } catch { continue }
    Log "[$Worker+] start $($c[0]) $($c[1]) seeds $s-$($s+9)"
    & $py -m bev_policy.evaluate --checkpoint $ck --episodes 10 --seed $s --num-scenarios 40000 --max-steps 1600 --traffic-density 0.05 --weather $c[0] --weather-level $c[1] --inference-size 640 --confidence-threshold 0.4 --stereo-scale 1.0 --output-dir $o
    Log "[$Worker+] done  $($c[0]) $($c[1]) seeds $s-$($s+9)"
  }
}
