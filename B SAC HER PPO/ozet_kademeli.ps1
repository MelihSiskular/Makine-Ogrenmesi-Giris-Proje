# Kademeli kosularin durumunu ozetler (egitim reposunun kokunden calistir).
$py = "$HOME\miniconda3\envs\park\python.exe"
Get-Process python -ErrorAction SilentlyContinue | Measure-Object | ForEach-Object { "calisan python: " + $_.Count }
foreach ($f in Get-ChildItem k_*.log) {
  $f.Name
  Get-Content $f | Select-String "^\[dogrulama\]|^\[final\]|^\[best\]|egitim suresi|Traceback" | Select-Object -Last 4
}
