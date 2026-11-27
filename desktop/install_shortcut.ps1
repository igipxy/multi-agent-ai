param(
    [switch]$Desktop
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$executable = Join-Path $PSScriptRoot 'dist\Ultralocal AI\Ultralocal AI.exe'
if (-not (Test-Path -LiteralPath $executable)) {
    throw "Packaged application is missing: $executable"
}
$folder = if ($Desktop) { [Environment]::GetFolderPath('Desktop') } else { $project }
$shortcutPath = Join-Path $folder 'Ultralocal AI.lnk'
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcutPath)
$shortcut.TargetPath = $executable
$shortcut.Arguments = ''
$shortcut.WorkingDirectory = $project
$shortcut.Description = 'Open the fully local Ultra-Efficient LLM Lab chat'
$shortcut.IconLocation = "$executable,0"
$shortcut.Save()
Write-Output $shortcutPath
