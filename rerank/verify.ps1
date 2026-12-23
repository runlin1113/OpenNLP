param([string]$Python = 'D:\Python311\python.exe')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$scorer = '.\.venv312\Scripts\python.exe'
$dir = 'results/20261223_system'
foreach ($split in @('train','dev')) {
    & $Python -m rerank.system compare $split
    if ($LASTEXITCODE) { throw "Ranking failed on $split" }
}
& $scorer -m rerank.evaluate
if ($LASTEXITCODE) { throw 'Evaluation failed' }
& $scorer -m rerank.diagnose
if ($LASTEXITCODE) { throw 'Audit failed' }
& $scorer -m baseline.score --data data/raw/reteco_v1.1 --runs "$dir/runs/Main" --split dev --out "$dir/official"
if ($LASTEXITCODE) { throw 'Score check failed' }
