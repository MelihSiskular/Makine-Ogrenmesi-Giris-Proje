# S5 DAYANIKLILIK TESTI: en iyi modelleri S2 (seviye 1) ve S3 (seviye 4) uzerinde gurultu seviyeleriyle test eder.
# Kullanim (egitim reposunun kokunden): powershell -ExecutionPolicy Bypass -File .\gurultu_testi.ps1 -Model runs\k_sac_s0\best_model.zip -Algo sac -Name sac_s0
param([string]$Model, [string]$Algo, [string]$Name)
$py = "$HOME\miniconda3\envs\park\python.exe"
$obs = 0.0, 0.02, 0.05, 0.1
$pos = 0.0, 0.1, 0.25, 0.5
$out = "gurultu_$Name.csv"
if (Test-Path $out) { Remove-Item $out }
for ($i = 0; $i -lt 4; $i++) {
  & $py test_modeli.py --algo $Algo --model $Model --levels 1,4 --episodes 200 --obs-noise $obs[$i] --pos-noise $pos[$i] --out $out --append
}
Write-Host "Bitti: $out"
