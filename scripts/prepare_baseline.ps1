param(
    [string]$Python = "python",
    [string]$DataDir = "data/raw/reteco_v1.1",
    [string]$OfficialRepo = "third_party/RETECO",
    [switch]$SkipInstall,
    [switch]$SkipDownload
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $repoRoot

function Get-ProjectPath([string]$RelativePath) {
    $candidate = [IO.Path]::GetFullPath((Join-Path $repoRoot $RelativePath))
    if (-not $candidate.StartsWith($repoRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Output must stay inside project: $candidate"
    }
    return $candidate
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Executable $Arguments" }
}

$officialCommit = "7ee8acfa711639290bed5ff5b5a5aad9480ba539"
$officialPath = Get-ProjectPath $OfficialRepo
$localData = Get-ProjectPath $DataDir
$venvPath = Get-ProjectPath ".venv312"
$venvPython = Join-Path $venvPath "Scripts/python.exe"
$env:TEMP = Get-ProjectPath ".local/tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Get-ProjectPath ".local/pip-cache"
$env:HF_HOME = Get-ProjectPath ".local/huggingface"
$env:HF_HUB_DISABLE_XET = "1"
$env:PYTHONUTF8 = "1"
foreach ($directory in @($env:TEMP, $env:PIP_CACHE_DIR, $env:HF_HOME)) {
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
}

if (-not (Test-Path -LiteralPath (Join-Path $officialPath ".git"))) {
    if (Test-Path -LiteralPath $officialPath) { throw "Refusing to overwrite existing non-Git directory: $officialPath" }
    New-Item -ItemType Directory -Path (Split-Path -Parent $officialPath) -Force | Out-Null
    Invoke-Checked "git" @("clone", "--depth", "1", "https://github.com/DataScienceUIBK/RETECO.git", $officialPath)
}
$head = & git -C $officialPath rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw "Cannot inspect official checkout" }
if ($head -ne $officialCommit) {
    $dirty = & git -C $officialPath status --porcelain
    if ($LASTEXITCODE -ne 0 -or $dirty) { throw "Official checkout must be clean before switching revision" }
    Invoke-Checked "git" @("-C", $officialPath, "fetch", "--depth", "1", "origin", $officialCommit)
    Invoke-Checked "git" @("-C", $officialPath, "checkout", "--detach", $officialCommit)
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    if ($SkipInstall) { throw "Environment missing; omit -SkipInstall and provide Python 3.12" }
    Invoke-Checked $Python @("-c", "import sys; assert sys.version_info[:2] == (3, 12), 'Use Python 3.12 for the verified Windows profile'")
    Invoke-Checked $Python @("-m", "venv", $venvPath)
}
Invoke-Checked $venvPython @("-c", "import sys; assert sys.version_info[:2] == (3, 12), 'Environment must use Python 3.12'")
if (-not $SkipInstall) {
    # Lock includes the complete observed analyzer-only Pyserini environment.
    Invoke-Checked $venvPython @("-m", "pip", "install", "--no-deps", "-r", "requirements-baseline.lock.txt")
}
Invoke-Checked $venvPython @("-c", "from baseline.runtime import configure_runtime; configure_runtime(); from pyserini.analysis import Analyzer, get_lucene_analyzer; import pytrec_eval; from gensim.models import LuceneBM25Model; print(Analyzer(get_lucene_analyzer()).analyze('The events happened in 2021 and 2023.'))")
if (-not $SkipDownload) {
    Invoke-Checked $venvPython @("-m", "baseline.download_data", "--out", $localData)
    Invoke-Checked $venvPython @("-m", "baseline.verify_download", "--data", $localData, "--out", "data/metadata/reteco_v11/download_inventory.json")
    Invoke-Checked $venvPython @("-m", "baseline.data_check", "--data", $localData, "--out", "data/metadata/reteco_v11")
}
Write-Host "Prepared local baseline profile at $repoRoot"
