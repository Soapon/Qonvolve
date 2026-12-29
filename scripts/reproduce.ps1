# Regenerates every result and figure in the repository from scratch.
#   .\scripts\reproduce.ps1          # full run (see README for runtime)
#   .\scripts\reproduce.ps1 -Quick   # reduced sizes, finishes in <10 min
param([switch]$Quick)

$ErrorActionPreference = "Stop"
$q = @()
if ($Quick) { $q = @("--quick") }

$py = Join-Path $PSScriptRoot "..\.venv\Scripts\qonvolve.exe"
if (-not (Test-Path $py)) { $py = "qonvolve" }  # fall back to PATH

& $py precompute-grid --config configs\grid-n9.yaml
& $py train-qcnn --config configs\train-n9.yaml
& $py compile-report --config configs\compile-report-qcnn.yaml
& $py compile-report --config configs\compile-report-etqcnn.yaml

foreach ($exp in @("phase-diagram", "noise-sweep", "error-budget",
                   "compilation", "sample-complexity")) {
    & $py run --config "configs\exp-$exp.yaml" @q
    & $py plot --config "configs\exp-$exp.yaml" @q
}
Write-Host "reproduction complete; data in results\, figures in docs\figures"
