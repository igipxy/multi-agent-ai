param(
    [Parameter(Mandatory = $true)][string]$ConfigPath,
    [int]$Port = 18091,
    [int]$Repeats = 1
)

# Separate diagnostic: sampling Windows WDDM counters perturbs timing, so do not
# combine these numbers with the throughput or TTFT measurements.
$ErrorActionPreference = 'Stop'
$project = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$config = Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json
$promptSuffix = if ($config.PSObject.Properties.Name -contains 'prompt_suffix') { [string]$config.prompt_suffix } else { ' /no_think' }
$templateKwargs = if ($config.PSObject.Properties.Name -contains 'chat_template_kwargs') { $config.chat_template_kwargs } else { $null }
$model = [IO.Path]::GetFullPath((Join-Path $project $config.model))
if (-not (Test-Path -LiteralPath $model)) { throw "Missing model: $model" }
$packageRoot = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages'
$server = Get-ChildItem -Path $packageRoot -Recurse -Filter 'llama-server.exe' -File -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match 'ggml\.llamacpp' } | Select-Object -First 1
if (-not $server) { throw 'llama-server.exe not found in WinGet packages' }
$results = Join-Path $project 'results'
New-Item -ItemType Directory -Force -Path $results | Out-Null
$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$stdoutLog = Join-Path $results "${stamp}_gpu_server_out.log"
$stderrLog = Join-Path $results "${stamp}_gpu_server_err.log"
$args = @('-m', $model, '-ngl', '99', '-t', [string]$config.threads, '-c', '2048', '-fa', [string]$config.flash_attention,
    '--host', '127.0.0.1', '--port', [string]$Port, '--parallel', '1', '--no-webui')
$process = Start-Process -FilePath $server.FullName -ArgumentList $args -PassThru -WindowStyle Hidden -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
$job = $null
try {
    $healthy = $false
    for ($i = 0; $i -lt 240; $i++) {
        if ($process.HasExited) { throw 'llama-server exited before ready' }
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 1
            if ($health.status -eq 'ok') { $healthy = $true; break }
        } catch { }
        Start-Sleep -Milliseconds 250
    }
    if (-not $healthy) { throw 'llama-server did not become healthy' }

    $job = Start-Job -ArgumentList $Port, $Repeats, $promptSuffix, $templateKwargs -ScriptBlock {
        param($PortNumber, $RequestCount, $Suffix, $TemplateKwargs)
        $body = @{
            model = 'local'
            messages = @(@{ role = 'user'; content = ('Write a numbered list from 1 to 100.' + $Suffix) })
            stream = $false
            temperature = 0.7
            max_tokens = 256
        }
        if ($TemplateKwargs) { $body.chat_template_kwargs = $TemplateKwargs }
        $payload = $body | ConvertTo-Json -Depth 6
        for ($requestIndex = 0; $requestIndex -lt $RequestCount; $requestIndex++) {
            Invoke-RestMethod -Uri "http://127.0.0.1:$PortNumber/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $payload -TimeoutSec 120 | Out-Null
        }
    }

    $samples = @()
    do {
        $counter = Get-Counter -Counter '\GPU Process Memory(*)\Shared Usage', '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop
        $mine = @($counter.CounterSamples | Where-Object { $_.InstanceName -match "^pid_$($process.Id)_" })
        if ($mine.Count -gt 0) {
            $shared = [double](($mine | Where-Object { $_.Path -like '*\shared usage' } | Measure-Object CookedValue -Sum).Sum)
            $dedicated = [double](($mine | Where-Object { $_.Path -like '*\dedicated usage' } | Measure-Object CookedValue -Sum).Sum)
            $samples += @{ local_time = (Get-Date).ToString('o'); shared_bytes = [int64]$shared; dedicated_bytes = [int64]$dedicated }
        }
        Start-Sleep -Milliseconds 200
    } while ($job.State -eq 'Running')
    Receive-Job $job -ErrorAction Stop | Out-Null
    $peakShared = if ($samples.Count) { [int64](($samples | Measure-Object shared_bytes -Maximum).Maximum) } else { $null }
    $peakDedicated = if ($samples.Count) { [int64](($samples | Measure-Object dedicated_bytes -Maximum).Maximum) } else { $null }
    $record = @{
        timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
        model_path = $model
        process_id = $process.Id
        sample_count = $samples.Count
        request_count = $Repeats
        windows_gpu_shared_peak_sample_bytes = $peakShared
        windows_gpu_dedicated_peak_sample_bytes = $peakDedicated
        samples = $samples
        limitation = 'WDDM process counters are sampled and may miss brief peaks; dedicated usage on an iGPU is still system RAM. This is separate from timing tests.'
    }
    $destination = Join-Path $results "${stamp}_gpu_memory.json"
    $record | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Saved $destination; shared peak sample $peakShared bytes; dedicated peak sample $peakDedicated bytes"
} finally {
    if ($job) { Remove-Job $job -Force -ErrorAction SilentlyContinue }
    if (-not $process.HasExited) { Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue }
}
