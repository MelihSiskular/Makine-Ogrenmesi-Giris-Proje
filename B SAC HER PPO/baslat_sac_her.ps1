# SAC+HER karsilastirma koşusunu baslatir: A = ortak odul (jerk 0.01), B = jerk kapali; ikisi de hedefe-goreli ozel ag girisi (her_features.py). Egitim reposunun kokunden calistir.
$ErrorActionPreference = "Stop"
$py = "$HOME\miniconda3\envs\park\python.exe"
$u = "https://raw.githubusercontent.com/emircanpalaa/Makine-Ogrenmesi-Giris-Proje/main"
Invoke-WebRequest "$u/Ortak/ortam_v3/rewards.py" -OutFile env\rewards.py
Invoke-WebRequest "$u/Ortak/ortam_v3/parking_env.py" -OutFile env\parking_env.py
Invoke-WebRequest "$u/B%20SAC%20HER%20PPO/train_sac_her.py" -OutFile train_sac_her.py
Invoke-WebRequest "$u/B%20SAC%20HER%20PPO/her_features.py" -OutFile her_features.py
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
$env:OMP_NUM_THREADS = "4"
Start-Process $py -ArgumentList "train_sac_her.py --level 0 --timesteps 500000 --run-name sac_her_v1_s0" -RedirectStandardOutput sac_a.log -RedirectStandardError sac_a.err -WindowStyle Hidden
Start-Process $py -ArgumentList "train_sac_her.py --level 0 --timesteps 500000 --jerk 0 --run-name sac_her_nojerk_s0" -RedirectStandardOutput sac_b.log -RedirectStandardError sac_b.err -WindowStyle Hidden
Start-Sleep -Seconds 20
Get-Process python | Select-Object Id, CPU
Get-ChildItem sac_a.log, sac_b.log | Select-Object Name, Length
Write-Host "Baslatildi. Ilerleme: Get-Content sac_a.log | Select-String 'total_timesteps|success_rate' | Select-Object -Last 4"
