# One line every five minutes: committed memory, the private bytes of all processes, what is left
# over (commit that belongs to no process), the size of pagefile.sys and free space on C:.
# Written on 2027-01-02 to find out how fast the unowned commit grows on this laptop.
param([string]$Log, [int]$Seconds = 300)
$ErrorActionPreference = 'SilentlyContinue'
while ($true) {
  $c = (Get-Counter '\Memory\Committed Bytes', '\Memory\Commit Limit', '\Process(_Total)\Private Bytes', '\Memory\Pool Paged Bytes', '\Memory\Pool Nonpaged Bytes').CounterSamples | ForEach-Object { [math]::Round($_.CookedValue / 1GB, 2) }
  $pf = [math]::Round((Get-ChildItem C:\ -Force -File | Where-Object Name -eq 'pagefile.sys').Length / 1GB, 2)
  $free = [math]::Round((Get-PSDrive C).Free / 1GB, 2)
  $chrome = [math]::Round(((Get-Process chrome | Measure-Object PrivateMemorySize64 -Sum).Sum) / 1GB, 2)
  $code = [math]::Round(((Get-Process Code | Measure-Object PrivateMemorySize64 -Sum).Sum) / 1GB, 2)
  "{0} commit={1}/{2} private={3} unowned={4} pools={5} pagefile={6} free={7} chrome={8} code={9}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $c[0], $c[1], $c[2], [math]::Round($c[0] - $c[2], 2), [math]::Round($c[3] + $c[4], 2), $pf, $free, $chrome, $code | Add-Content -Path $Log -Encoding utf8
  Start-Sleep -Seconds $Seconds
}
