param(
    [string]$Wheelhouse = ''
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspace = (Resolve-Path (Join-Path $project '..\..')).Path
$environment = Join-Path $workspace 'work\tinylm-venv314'
$python = Join-Path $environment 'Scripts\python.exe'
$requirements = Join-Path $project 'experiments\tinylm\requirements.txt'

if (-not (Test-Path -LiteralPath $python)) {
    & py -3.14 -m venv $environment
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.14 TinyLM runtime creation failed' }
}
$pipArgs = @('-m', 'pip', 'install')
if ($Wheelhouse) {
    $localWheels = (Resolve-Path -LiteralPath $Wheelhouse).Path
    $pipArgs += @('--no-index', '--find-links', $localWheels)
}
$pipArgs += @('-r', $requirements)
& $python @pipArgs
if ($LASTEXITCODE -ne 0) { throw 'TinyLM CPU dependencies failed to install' }
& $python -B -c 'import torch, tokenizers; print(torch.__version__, tokenizers.__version__)'
if ($LASTEXITCODE -ne 0) { throw 'TinyLM runtime verification failed' }
Write-Output $python
