param(
    [string]$OutputPath = (Join-Path $PSScriptRoot '..\results\hardware.json')
)

$ErrorActionPreference = 'Stop'
$system = Get-CimInstance Win32_ComputerSystem
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$gpu = Get-CimInstance Win32_VideoController | Select-Object -First 1
$memory = @(Get-CimInstance Win32_PhysicalMemory)
$os = Get-CimInstance Win32_OperatingSystem
$disk = Get-PSDrive C
$battery = Get-CimInstance Win32_Battery | Select-Object -First 1
$vulkanSummary = if (Get-Command vulkaninfo -ErrorAction SilentlyContinue) {
    (vulkaninfo --summary 2>&1 | Out-String)
} else { $null }

$snapshot = [ordered]@{
    captured_local = (Get-Date).ToString('o')
    computer = @{ manufacturer = $system.Manufacturer; model = $system.Model }
    cpu = @{ name = $cpu.Name.Trim(); cores = $cpu.NumberOfCores; logical_processors = $cpu.NumberOfLogicalProcessors }
    memory = @{
        usable_bytes = [int64]$system.TotalPhysicalMemory
        installed_module_bytes = [int64](($memory | Measure-Object Capacity -Sum).Sum)
        modules = @($memory | ForEach-Object { @{ capacity_bytes = [int64]$_.Capacity; configured_mt_s = $_.ConfiguredClockSpeed } })
    }
    gpu = @{ name = $gpu.Name; reported_adapter_bytes = [int64]$gpu.AdapterRAM; driver_version = $gpu.DriverVersion }
    os = @{ caption = $os.Caption; version = $os.Version; architecture = $os.OSArchitecture }
    c_drive_free_bytes = [int64]$disk.Free
    battery = if ($battery) { @{ status_code = $battery.BatteryStatus; charge_percent = $battery.EstimatedChargeRemaining } } else { $null }
    vulkan_summary = $vulkanSummary
}

$destination = [System.IO.Path]::GetFullPath($OutputPath)
New-Item -ItemType Directory -Force -Path (Split-Path $destination) | Out-Null
$snapshot | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $destination -Encoding utf8
Write-Output "Saved $destination"
