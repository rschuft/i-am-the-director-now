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

foreach ($name in 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONHOME', 'PYTHONPATH') {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}

Write-Host "[start] http://127.0.0.1:$Port/"
& $Py -I -m i_am_the_director_now --port $Port
exit $LASTEXITCODE
