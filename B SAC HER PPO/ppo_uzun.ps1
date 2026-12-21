# PPO UZUN KOSU: 20M adim, 3 seed, kademeli S1(0) -> S2(1M) -> S3(4M). Mevcut SAC kosularini durdurmaz. Egitim reposunun kokunden calistir.
$ErrorActionPreference = "Stop"
$py = "$HOME\miniconda3\envs\park\python.exe"
$env:OMP_NUM_THREADS = "2"
foreach ($s in 0,1,2) {
  $n = "k_ppo20_s$s"
  $a = "train_ppo_stages.py --stages 0:0,1000000:1,4000000:4 --timesteps 20000000 --eval-freq 1000000 --seed $s --run-name $n"
  Start-Process $py -ArgumentList $a -RedirectStandardOutput "$n.log" -RedirectStandardError "$n.err" -WindowStyle Hidden
}
Start-Sleep -Seconds 20
Get-Process python | Select-Object Id, CPU
Write-Host "PPO uzun kosu basladi (3 kosu). Tahmini sure 5-6 saat."
