# Run the whole pipeline on Windows. Usage, from the repo folder with the wq env active:
#   powershell -ExecutionPolicy Bypass -File run_all.ps1
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -DataRoot "D:\data\WaterQuality"
param([string]$DataRoot = "")

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
if ($DataRoot -ne "") { $env:WQ_DATA_ROOT = $DataRoot }

$steps = @(
    @("scripts\01_explore_data.py"),
    @("scripts\02_build_features.py", "--quicklook"),
    @("scripts\03_extract_embeddings.py"),
    @("scripts\04_finetune_cnn.py"),
    @("scripts\05_compare_models.py"),
    @("scripts\06_small_data_model.py"),
    @("scripts\07_few_label_vision.py")
)
foreach ($s in $steps) {
    Write-Host "`n=== python $($s -join ' ') ===" -ForegroundColor Cyan
    python @s
    if ($LASTEXITCODE -ne 0) { Write-Host "Stopped: $($s[0]) failed." -ForegroundColor Red; exit $LASTEXITCODE }
}
Write-Host "`nDone. Results: $PSScriptRoot\outputs\05_compare\results.md, outputs\06_small_data\results.md and outputs\07_few_label_vision\results.md" -ForegroundColor Green
