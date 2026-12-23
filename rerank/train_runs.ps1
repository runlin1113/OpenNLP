param([string]$Python = 'D:\Python311\python.exe')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
& $Python -m rerank.system fit
if ($LASTEXITCODE) { throw 'Training failed' }
foreach ($split in @('train','dev')) {
    & $Python -m rerank.system compare $split
    if ($LASTEXITCODE) { throw "Ranking failed on $split" }
}
