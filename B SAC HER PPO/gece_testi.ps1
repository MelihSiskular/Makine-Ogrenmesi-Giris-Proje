# GECE TESTI: 4 kosu birden (CPU'da paralel). Egitim reposunun kokunden calistir.
#  1) SAC+HER jerk 0.01 (ortak odul) seed 0   2) SAC+HER jerk kapali seed 0   3) SAC+HER jerk 0.01 seed 1   4) PPO (ortak odul v1) L0
$ErrorActionPreference = "Stop"
$py = "$HOME\miniconda3\envs\park\python.exe"
$u = "https://raw.githubusercontent.com/emircanpalaa/Makine-Ogrenmesi-Giris-Proje/main"
Invoke-WebRequest "$u/Ortak/ortam_v3/rewards.py" -OutFile env\rewards.py
Invoke-WebRequest "$u/Ortak/ortam_v3/parking_env.py" -OutFile env\parking_env.py
Invoke-WebRequest "$u/B%20SAC%20HER%20PPO/train_sac_her.py" -OutFile train_sac_her.py
Invoke-WebRequest "$u/B%20SAC%20HER%20PPO/her_features.py" -OutFile her_features.py
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
$env:OMP_NUM_THREADS = "3"
$runs = @(
  @("g_sac_her_j01_s0", "train_sac_her.py --level 0 --timesteps 1000000 --seed 0 --run-name g_sac_her_j01_s0"),
  @("g_sac_her_j0_s0",  "train_sac_her.py --level 0 --timesteps 1000000 --seed 0 --jerk 0 --run-name g_sac_her_j0_s0"),
  @("g_sac_her_j01_s1", "train_sac_her.py --level 0 --timesteps 1000000 --seed 1 --run-name g_sac_her_j01_s1"),
  @("g_ppo_v1_L0",      "train.py --algo ppo --level 0 --timesteps 1000000 --seed 0 --run-name g_ppo_v1_L0")
)
foreach ($r in $runs) {
  Start-Process $py -ArgumentList $r[1] -RedirectStandardOutput ($r[0] + ".log") -RedirectStandardError ($r[0] + ".err") -WindowStyle Hidden
}
Start-Sleep -Seconds 30
Get-Process python | Select-Object Id, CPU
Get-ChildItem g_*.log | Select-Object Name, Length
Write-Host "Gece testi basladi. Sabah: ozet icin 'ozet' komutlari sohbette."
