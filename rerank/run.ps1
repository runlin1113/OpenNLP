param(
    [string]$Split = 'dev',
    [string]$Python = 'python',
    [string]$FeaturePython = '.\.venv312\Scripts\python.exe',
    [string]$NeuralPython = '.\results\20261220_parallel_runlin\track_R_reranker\env\Scripts\python.exe',
    [string]$Runs,
    [string]$Data = 'data/raw/reteco_v1.1/track1_tempo',
    [string]$Output = 'results/20261223_inference',
    [switch]$UseExistingDevScores
)
function Invoke-NativeStep {
    param([string]$Exe, [string[]]$Arguments, [string]$Label)
    # Windows PowerShell 5.1 wraps bare native stderr (e.g. transformers progress
    # bars) as a terminating error under ErrorActionPreference=Stop. Keep strict
    # cmdlet errors, but judge child Python processes by their exit code only.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $Exe @Arguments } finally { $ErrorActionPreference = $previous }
    if ($LASTEXITCODE -ne 0) { throw "$Label failed (exit $LASTEXITCODE)" }
}
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$vars = @('RETECO_DATA','RETECO_RUNS','RETECO_MODELS','RETECO_OUT','HF_HUB_OFFLINE')
$old = @{}
foreach ($key in $vars) { $old[$key] = [Environment]::GetEnvironmentVariable($key) }
try {
    if ($Split -notmatch '^[a-z0-9_]+$') { throw 'Invalid split' }
    if ($UseExistingDevScores -and ($Runs -or $Split -ne 'dev' -or $Data -ne 'data/raw/reteco_v1.1/track1_tempo')) {
        throw 'Only the original dev candidates may reuse the stored MiniLM scores.'
    }
    $env:RETECO_DATA = $Data
    $env:RETECO_RUNS = if ($Runs) { $Runs } else { $null }
    $env:RETECO_MODELS = 'rerank/release'
    $env:RETECO_OUT = $Output
    $env:HF_HUB_OFFLINE = '1'
    if (Test-Path -LiteralPath "$Output/$Split.npz") { throw 'Use a fresh output folder to preserve prior results.' }
    New-Item -ItemType Directory -Force -Path $Output | Out-Null
    if ($UseExistingDevScores) {
        Copy-Item -LiteralPath 'results/20261223_system/dev.ce.gz' -Destination "$Output/dev.ce.gz"
    } else {
        Invoke-NativeStep $NeuralPython @('-m','rerank.neural',$Split) 'MiniLM inference'
    }
    Invoke-NativeStep $FeaturePython @('-m','rerank.features',$Split) 'Feature extraction'
    Invoke-NativeStep $Python @('-m','rerank.system','infer',$Split) 'Ranking'
    Write-Output (Resolve-Path -LiteralPath "$Output/runs/Main").Path
} finally {
    foreach ($key in $vars) { [Environment]::SetEnvironmentVariable($key, $old[$key]) }
    Pop-Location
}
