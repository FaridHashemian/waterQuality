# Steps 8 to 10: 32 tiles per photo, many pretrained models, comparison. From the repo folder:
#   powershell -ExecutionPolicy Bypass -File run_tiles.ps1
# Stops and restarts safely: finished photos and models are not repeated.
param([string]$DataRoot = "", [switch]$With7B)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
if ($DataRoot -ne "") { $env:WQ_DATA_ROOT = $DataRoot }

$embed = @("scripts\09_embed_many.py")
if ($With7B) { $embed += "--with-7b" }
$steps = @( @("scripts\08_tiles32.py"), $embed, @("scripts\10_compare_many.py") )
foreach ($s in $steps) {
    Write-Host "`n=== python $($s -join ' ') ===" -ForegroundColor Cyan
    python @s
    if ($LASTEXITCODE -ne 0) { Write-Host "Stopped: $($s[0]) failed." -ForegroundColor Red; exit $LASTEXITCODE }
}
Write-Host "`nDone. Results: $PSScriptRoot\outputs\10_compare_many\results.md" -ForegroundColor Green
