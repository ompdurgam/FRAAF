# Requires: an existing Python environment with dependencies installed
# Usage: powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1

param(
    [string[]] $Tickers = @(),
    [switch] $SkipExtraction,
    [switch] $SkipRatios,
    [switch] $SkipForecasts
)

$ErrorActionPreference = "Stop"

Write-Host "============================================================"
Write-Host " FRAAF Pipeline (PowerShell Runner)" -ForegroundColor Cyan
Write-Host "============================================================"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = (Get-Command python).Source

Write-Host "Repo: $RepoRoot"
Write-Host "Python: $PythonExe"

$argsList = @()
if ($Tickers.Count -gt 0) { $argsList += "--tickers"; $argsList += $Tickers }
if ($SkipExtraction) { $argsList += "--skip-extraction" }
if ($SkipRatios) { $argsList += "--skip-ratios" }
if ($SkipForecasts) { $argsList += "--skip-forecasts" }

& $PythonExe "$RepoRoot\scripts\pipeline.py" $argsList

Write-Host "Done." -ForegroundColor Green