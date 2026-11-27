param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $ProjectRoot).Path
$migration = Join-Path $root 'migration'
$archive = Join-Path $migration 'ultralocal-ai-safe-handoff-20261019.zip'
$stage = Join-Path $migration '.safe-handoff-stage'

function Relative-Path([string]$path) {
    [IO.Path]::GetRelativePath($root, $path).Replace('\', '/')
}

function File-Record([IO.FileInfo]$file, [string]$classification) {
    [ordered]@{
        path = Relative-Path $file.FullName
        bytes = $file.Length
        sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        classification = $classification
    }
}

$safe = [System.Collections.Generic.List[IO.FileInfo]]::new()
$allowedExtensions = @('.py', '.ps1', '.md', '.json', '.yaml', '.yml', '.txt', '.spec')
$all = Get-ChildItem -LiteralPath $root -Recurse -File -Force -ErrorAction SilentlyContinue
foreach ($file in $all) {
    $rel = Relative-Path $file.FullName
    if ($rel -eq 'PROJECT_MANIFEST.json') { continue }
    if ($rel -match '(^|/)(__pycache__|\.pytest_cache|dist|build)(/|$)') { continue }
    if ($rel -match '^migration/(\.safe-handoff-stage|ultralocal-ai-safe-handoff|SAFE_ARCHIVE_SHA256)') { continue }
    if ($rel -match '^data/desktop/') { continue }
    if ($rel -match '\.(pt|pth|bin|gguf|sqlite3|db|log|pyc|pyd|dll|exe|lnk|png|ico)$') { continue }
    if ($rel -match '/(raw|processed|acquired-[^/]+)/') { continue }
    if ($rel -match '/datasets/.+\.(jsonl|txt)$') { continue }
    if ($allowedExtensions -notcontains $file.Extension.ToLowerInvariant()) { continue }
    $safe.Add($file)
}

$private = @(
    'data/desktop/conversations.sqlite3',
    'data/desktop/settings.json',
    'data/desktop/llama-server.log'
)

$checkpoints = Get-ChildItem -LiteralPath $root -Recurse -File -Filter '*.pt' -ErrorAction SilentlyContinue |
    Sort-Object FullName | ForEach-Object { File-Record $_ 'checkpoint-local-only' }
$tokenizers = Get-ChildItem -LiteralPath $root -Recurse -File -Filter 'tokenizer.json' -ErrorAction SilentlyContinue |
    Sort-Object FullName | ForEach-Object { File-Record $_ 'tokenizer-local-only' }

$criticalDataPaths = @(
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/manifest.json',
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/train.bin',
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/train_en.bin',
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/train_id.bin',
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/validation.bin',
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/validation_en.bin',
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/validation_id.bin',
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/test.bin',
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/test_en.bin',
    'experiments/evolution/foundation_v10/datasets/local-e-book-holdout-20261019/test_id.bin',
    'experiments/evolution/foundation_v10/datasets/frozen-e-book-holdout-20261019.json'
)
$criticalData = foreach ($rel in $criticalDataPaths) {
    $file = Get-Item -LiteralPath (Join-Path $root $rel.Replace('/', '\'))
    File-Record $file 'critical-corpus-identity'
}

$workspace = (Resolve-Path (Join-Path $root '..\..')).Path
$modelsDir = Join-Path $workspace 'work\models'
$models = if (Test-Path -LiteralPath $modelsDir) {
    Get-ChildItem -LiteralPath $modelsDir -File -Filter '*.gguf' | Sort-Object Name | ForEach-Object {
        [ordered]@{
            path = [IO.Path]::GetRelativePath($workspace, $_.FullName).Replace('\', '/')
            bytes = $_.Length
            sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            classification = 'external-model-local-only'
        }
    }
} else { @() }

$safeRecords = $safe | Sort-Object FullName | ForEach-Object { File-Record $_ 'safe-transfer' }
$summary = [ordered]@{
    safe_transfer_files = @($safeRecords).Count
    safe_transfer_bytes = [long](($safe | Measure-Object Length -Sum).Sum)
    checkpoint_files = @($checkpoints).Count
    checkpoint_bytes = [long]((Get-ChildItem -LiteralPath $root -Recurse -File -Filter '*.pt' -ErrorAction SilentlyContinue |
        Measure-Object Length -Sum).Sum)
    tokenizer_files = @($tokenizers).Count
    external_gguf_files = @($models).Count
    external_gguf_bytes = if (Test-Path -LiteralPath $modelsDir) {
        [long]((Get-ChildItem -LiteralPath $modelsDir -File -Filter '*.gguf' | Measure-Object Length -Sum).Sum)
    } else { 0 }
}

$manifest = [ordered]@{
    schema = 1
    generated_local = (Get-Date).ToString('o')
    project_root_at_audit = $root
    git_repository = $false
    history_basis = 'versioned project files; no .git metadata present'
    summary = $summary
    safe_transfer_files = @($safeRecords)
    critical_data = @($criticalData)
    tokenizers = @($tokenizers)
    checkpoints = @($checkpoints)
    external_models = @($models)
    private_excluded_paths = $private
    excluded_categories = @(
        'desktop/dist and build outputs',
        'virtual environments and WinGet installation',
        'raw and processed dataset text except metadata/manifests',
        'packed datasets except critical identity records',
        'PyTorch checkpoints',
        'GGUF model files',
        'SQLite chat history, settings, and logs',
        'caches and compiled files'
    )
    inaccessible = @(
        [ordered]@{
            path = '%LOCALAPPDATA%/Microsoft/WinGet/Packages/ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe/llama-server.exe'
            evidence = 'saved project results identify build b11540 commit 1e6f04a75'
            missing_verification = 'current executable bytes and SHA-256 inaccessible in audit sandbox'
        }
    )
}

$manifestPath = Join-Path $root 'PROJECT_MANIFEST.json'
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding utf8

if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
New-Item -ItemType Directory -Path $stage | Out-Null
foreach ($file in $safe) {
    $rel = Relative-Path $file.FullName
    $destination = Join-Path $stage $rel.Replace('/', '\')
    $parent = Split-Path -Parent $destination
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    Copy-Item -LiteralPath $file.FullName -Destination $destination
}
Copy-Item -LiteralPath $manifestPath -Destination (Join-Path $stage 'PROJECT_MANIFEST.json')

if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $archive -CompressionLevel Optimal
$archiveInfo = Get-Item -LiteralPath $archive
$archiveHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
@(
    "file: $($archiveInfo.Name)",
    "bytes: $($archiveInfo.Length)",
    "sha256: $archiveHash"
) | Set-Content -LiteralPath (Join-Path $migration 'SAFE_ARCHIVE_SHA256.txt') -Encoding utf8
Remove-Item -LiteralPath $stage -Recurse -Force

[pscustomobject]@{ Archive = $archive; Bytes = $archiveInfo.Length; SHA256 = $archiveHash; SafeFiles = $safe.Count }
