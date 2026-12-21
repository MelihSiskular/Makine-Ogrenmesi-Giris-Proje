# KADEMELI GECE KOSUSU (S1 -> S2 -> S3, kunye v10): 7 paralel kosu. Egitim reposunun kokunden calistir.
#  SAC+HER (lr 3e-4) seed 0,1,2 ; kontrol: SAC+HER lr 1e-3 seed 0 ; PPO seed 0,1,2  (hepsi ortak odul v1)
$ErrorActionPreference = "Stop"
$py = "$HOME\miniconda3\envs\park\python.exe"
$u = "https://raw.githubusercontent.com/emircanpalaa/Makine-Ogrenmesi-Giris-Proje/main"
Invoke-WebRequest "$u/Ortak/ortam_v3/rewards.py" -OutFile env\rewards.py
Invoke-WebRequest "$u/Ortak/ortam_v3/parking_env.py" -OutFile env\parking_env.py
foreach ($f in "train_sac_her.py","train_ppo_stages.py","her_features.py","kademeli.py") {
  Invoke-WebRequest "$u/B%20SAC%20HER%20PPO/$f" -OutFile $f
}
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
$env:OMP_NUM_THREADS = "2"
$sac = "--stages 0:0,150000:1,500000:4 --timesteps 1500000"
$ppo = "--stages 0:0,500000:1,1500000:4 --timesteps 5000000"
$runs = @(
  @("k_sac_s0",     "train_sac_her.py $sac --seed 0 --run-name k_sac_s0"),
  @("k_sac_s1",     "train_sac_her.py $sac --seed 1 --run-name k_sac_s1"),
  @("k_sac_s2",     "train_sac_her.py $sac --seed 2 --run-name k_sac_s2"),
  @("k_sac_lr1e3",  "train_sac_her.py $sac --seed 0 --lr 0.001 --run-name k_sac_lr1e3"),
  @("k_ppo_s0",     "train_ppo_stages.py $ppo --seed 0 --run-name k_ppo_s0"),
  @("k_ppo_s1",     "train_ppo_stages.py $ppo --seed 1 --run-name k_ppo_s1"),
  @("k_ppo_s2",     "train_ppo_stages.py $ppo --seed 2 --run-name k_ppo_s2")
)
foreach ($r in $runs) {
  Start-Process $py -ArgumentList $r[1] -RedirectStandardOutput ($r[0] + ".log") -RedirectStandardError ($r[0] + ".err") -WindowStyle Hidden
}
Start-Sleep -Seconds 40
Get-Process python | Select-Object Id, CPU
Get-ChildItem k_*.log | Select-Object Name, Length
Write-Host "Kademeli kosu basladi (7 kosu). Tahmini sure: SAC ~8-9 saat, PPO ~2-3 saat."
