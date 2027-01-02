# Watches C: while a training job runs on the laptop. Every 10 s: free space, pagefile.sys size,
# committed memory, the training process's private bytes. Under 2 GB free: records what is large
# and new, stops the training and leaves a stop file for the loop.
param([string]$Log, [string]$StopFile)
$ErrorActionPreference = 'SilentlyContinue'
$snap = $false
while ($true) {
  $free = [math]::Round((Get-PSDrive C).Free / 1GB, 2)
  $pf = [math]::Round((Get-ChildItem C:\ -Force -File | Where-Object Name -eq 'pagefile.sys').Length / 1GB, 2)
  $c = Get-Counter '\Memory\Committed Bytes', '\Memory\Commit Limit', '\Memory\Available Bytes'
  $v = $c.CounterSamples | ForEach-Object { [math]::Round($_.CookedValue / 1GB, 1) }
  $py = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'reco train run' }
  $priv = [math]::Round((($py | ForEach-Object { (Get-Process -Id $_.ProcessId).PrivateMemorySize64 }) | Measure-Object -Sum).Sum / 1GB, 2)
  $gpu = (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  "{0} free={1} pagefile={2} commit={3}/{4} avail={5} train_priv={6} gpu_mb={7} n={8}" -f (Get-Date -Format 'HH:mm:ss'), $free, $pf, $v[0], $v[1], $v[2], $priv, $gpu, @($py).Count | Add-Content -Path $Log -Encoding utf8
  if ($free -lt 6 -and -not $snap) {
    $snap = $true
    "--- snapshot at free=$free" | Add-Content $Log
    Get-ChildItem C:\ -Force -File | ForEach-Object { "root {0,8:N2} GB {1}" -f ($_.Length / 1GB), $_.Name } | Add-Content $Log
    $since = (Get-Date).AddMinutes(-30)
    foreach ($d in @($env:TEMP, 'C:\Windows\Temp', "$env:LOCALAPPDATA\NVIDIA", "$env:LOCALAPPDATA\NVIDIA Corporation", 'C:\ProgramData\NVIDIA Corporation', "$env:LOCALAPPDATA\Google\Chrome\User Data\Default\Cache", 'C:\Users\Shubhro Dev\Desktop\RecoApp')) {
      Get-ChildItem $d -Recurse -File -Force | Where-Object { $_.LastWriteTime -gt $since -and $_.Length -gt 200MB } | ForEach-Object { "big {0,8:N2} GB {1}" -f ($_.Length / 1GB), $_.FullName } | Add-Content $Log
    }
    "--- end snapshot" | Add-Content $Log
  }
  if ($free -lt 2) {
    "GUARD: under 2 GB free, stopping the training" | Add-Content $Log
    New-Item -ItemType File -Path $StopFile -Force | Out-Null
    $py | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    break
  }
  if ((Test-Path $StopFile) -or (Select-String -Path 'C:\Users\Shubhro Dev\Desktop\RecoApp\artifacts\logs\tune-laptop.log' -Pattern 'ALLDONE' -Quiet)) { "guard ends" | Add-Content $Log; break }
  Start-Sleep -Seconds 10
}
