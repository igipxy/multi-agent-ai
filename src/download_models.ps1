param([switch]$Include1_7B, [switch]$Include4B, [switch]$IncludeHybrid2B)

$ErrorActionPreference = 'Stop'
$modelDir = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..\work\models'))
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null

$models = @(
    @{
        name = 'Qwen3-0.6B-Q8_0.gguf'
        url = 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf'
        sha256 = '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
    }
)
if ($Include1_7B) {
    $models += @{
        name = 'Qwen3-1.7B-Q4_K_M.gguf'
        url = 'https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/7fb011e9aee6e4dc7adf8430df9ea8de6a466aa3/Qwen3-1.7B-Q4_K_M.gguf'
        sha256 = '228fb5627f7510b8b3516cdb6435e4b0d2a2bf330fe5b0ab19284a3570a8bb1f'
    }
}
if ($Include4B) {
    $models += @{
        name = 'Qwen3-4B-Q4_K_M.gguf'
        url = 'https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf'
        sha256 = '7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5'
    }
}
if ($IncludeHybrid2B) {
    $models += @{
        name = 'Qwen3.5-2B-Q4_K_M.gguf'
        url = 'https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf'
        sha256 = 'aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223'
    }
}

foreach ($model in $models) {
    $destination = Join-Path $modelDir $model.name
    if (Test-Path -LiteralPath $destination) {
        $currentHash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($currentHash -eq $model.sha256) {
            Write-Output "Verified existing $destination"
            continue
        }
        throw "Existing file has unexpected SHA-256: $destination"
    }
    $partial = "$destination.partial"
    & curl.exe -L --fail --retry 3 --output $partial $model.url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $($model.name)" }
    $actual = (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $model.sha256) { throw "SHA-256 mismatch: $($model.name)" }
    Move-Item -LiteralPath $partial -Destination $destination
    Write-Output "Downloaded and verified $destination"
}
