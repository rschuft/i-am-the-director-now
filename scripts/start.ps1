#Requires -Version 7.0
<#
.SYNOPSIS
    Starts I Am the Director Now on the IPv4 loopback address (127.0.0.1) only.

.DESCRIPTION
    Runs the application with the clone-local .venv interpreter in isolated mode
    (no user site-packages, no PYTHON* environment variables). It never installs or
    updates dependencies; run scripts/bootstrap.ps1 first. Stop with Ctrl+C.

.PARAMETER Port
    Loopback TCP port (default 8765).
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8765
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Py -PathType Leaf)) {
    throw "No clone-local environment at $Py. Run scripts\bootstrap.ps1 first."
}

$WebIndex = Join-Path $Repo 'web\dist\index.html'
if (-not (Test-Path -LiteralPath $WebIndex -PathType Leaf)) {
    throw "The browser UI is not built ($WebIndex is missing). Run scripts\bootstrap.ps1 first; it builds web\dist with Node.js."
}

foreach ($name in 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONHOME', 'PYTHONPATH') {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}

Write-Host "[start] Open http://127.0.0.1:$Port/ in your browser (Ctrl+C stops the app)"
& $Py -I -m i_am_the_director_now --port $Port
exit $LASTEXITCODE
