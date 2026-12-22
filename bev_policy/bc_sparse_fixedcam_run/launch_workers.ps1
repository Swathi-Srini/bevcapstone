cd D:\bev_Fresh\bcsparse_fixedcam
while (-not ((Test-Path checkpoint_sha256.txt) -and ((Get-Content checkpoint_sha256.txt -Raw).Trim().Length -gt 10))) { Start-Sleep 60 }
Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','run_bcsparse_main.ps1','-Worker','A' -WindowStyle Hidden -RedirectStandardOutput evalA_stdout.txt -RedirectStandardError evalA_stderr.txt
Start-Sleep 30
Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','run_bcsparse_main.ps1','-Worker','B' -WindowStyle Hidden -RedirectStandardOutput evalB_stdout.txt -RedirectStandardError evalB_stderr.txt
