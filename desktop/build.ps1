$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspace = (Resolve-Path (Join-Path $project '..\..')).Path
$venv = Join-Path $workspace 'work\desktop-venv314'
$python = Join-Path $venv 'Scripts\python.exe'
$dist = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot 'dist\Ultralocal AI'))
if (-not $dist.StartsWith($project + [IO.Path]::DirectorySeparatorChar,
        [StringComparison]::OrdinalIgnoreCase)) {
    throw "Build output escaped the project: $dist"
}
if (-not (Test-Path -LiteralPath $python)) {
    & py -3.14 -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.14 environment creation failed' }
}
& $python -m pip install -r (Join-Path $PSScriptRoot 'build-requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Build dependencies failed to install' }
Push-Location $project
try {
    & $python -m desktop.make_icon
    if ($LASTEXITCODE -ne 0) { throw 'Icon creation failed' }
    & $python -m PyInstaller --noconfirm `
        --distpath (Join-Path $PSScriptRoot 'dist') `
        --workpath (Join-Path $workspace 'work\pyinstaller-build314') `
        (Join-Path $PSScriptRoot 'Ultralocal AI.spec')
    if ($LASTEXITCODE -ne 0) { throw 'Executable build failed' }
} finally {
    Pop-Location
}
Write-Output (Join-Path $dist 'Ultralocal AI.exe')
