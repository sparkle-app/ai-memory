[CmdletBinding()]
param(
    [switch]$StartMenu,
    [string]$DataDir = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$launcherPath = Join-Path $repoRoot "start-ui.cmd"
if (-not (Test-Path -LiteralPath $launcherPath)) {
    throw "Launcher not found: $launcherPath"
}

$shell = New-Object -ComObject WScript.Shell

function New-AiMemoryShortcut {
    param(
        [Parameter(Mandatory = $true)][string]$ShortcutPath
    )
    $shortcut = $shell.CreateShortcut($ShortcutPath)
    $shortcut.TargetPath = $launcherPath
    $shortcut.WorkingDirectory = $repoRoot
    if (-not [string]::IsNullOrWhiteSpace($DataDir)) {
        $shortcut.Arguments = '"' + $DataDir.Trim('"') + '"'
    }
    $shortcut.Description = "ai-memory local Web UI"
    $shortcut.WindowStyle = 1
    $shortcut.Save()
    Write-Output "Created shortcut: $ShortcutPath -> $launcherPath"
}

$desktopDir = [Environment]::GetFolderPath("Desktop")
if ([string]::IsNullOrWhiteSpace($desktopDir)) {
    throw "Could not resolve Desktop folder path."
}
New-AiMemoryShortcut -ShortcutPath (Join-Path $desktopDir "ai-memory.lnk")

if ($StartMenu) {
    $programsDir = [Environment]::GetFolderPath("Programs")
    if ([string]::IsNullOrWhiteSpace($programsDir)) {
        throw "Could not resolve Start Menu Programs folder path."
    }
    New-AiMemoryShortcut -ShortcutPath (Join-Path $programsDir "ai-memory.lnk")
}
