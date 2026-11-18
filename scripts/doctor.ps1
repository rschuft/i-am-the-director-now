#Requires -Version 7.0
<#
.SYNOPSIS
    Read-only diagnosis of this I Am the Director Now installation.

.DESCRIPTION
    Prints one line per check - OK, WARN or FAIL - with the fix for anything that
    is not OK, and exits with code 1 when any check FAILs. It changes nothing: no
    installs, downloads, repairs or rewrites.

    This script checks what needs no .venv (Windows, PowerShell, Git, the base
    CPython 3.12 and the .venv interpreter); the rest runs in the clone's .venv
    (python -m i_am_the_director_now.doctor): .venv against uv.lock (uv sync --check)
    and pip check, the pinned uv and llama.cpp hashes, FFmpeg identity and encoders,
    web\dist against its sources (Node.js only when a rebuild is needed), the NVIDIA
    GPU and driver, free disk on the clone's drive, RAM, the model bundles, the
    Hugging Face login (yes/no only; the token is never read), model overrides, the
    scene database schema version, the media tree against its 2 GiB ceiling, and
    whether the port is free.

.PARAMETER Deep
    Also re-hash every model file against models.lock.json (about 75 GB to read).
    By default model files are compared by size with the verified manifest.

.PARAMETER Port
    The port start.ps1 will use (default 8765).
#>
[CmdletBinding()]
param(
    [switch]$Deep,
    [ValidateRange(1, 65535)]
    [int]$Port = 8765
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Repo '.venv\Scripts\python.exe'
$Bootstrap = 'pwsh -NoProfile -File scripts\bootstrap.ps1'
$script:Failed = $false

function Write-Check([string]$Status, [string]$Name, [string]$Detail, [string]$Fix = '') {
    $line = '{0,-4}  {1}: {2}' -f $Status, $Name, $Detail
    if ($Fix -and $Status -ne 'OK') { $line += "  -> fix: $Fix" }
    $color = @{ OK = 'Green'; WARN = 'Yellow'; FAIL = 'Red' }[$Status]
    Write-Host $line -ForegroundColor $color
    if ($Status -eq 'FAIL') { $script:Failed = $true }
}

foreach ($name in 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONHOME', 'PYTHONPATH') {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}

# Windows and PowerShell
$os = [Environment]::OSVersion.Version
if ($IsWindows -and [Environment]::Is64BitOperatingSystem) {
    $status = if ($os.Build -ge 22000) { 'OK' } else { 'WARN' }
    Write-Check $status 'windows' "Windows $($os.Major).$($os.Minor) build $($os.Build), 64-bit" 'Windows 11 x64 is the supported system'
}
else {
    Write-Check 'FAIL' 'windows' "$([Runtime.InteropServices.RuntimeInformation]::OSDescription) is not 64-bit Windows" 'run on Windows 11 x64'
}
Write-Check 'OK' 'powershell' "PowerShell $($PSVersionTable.PSVersion)"
$longPaths = Get-ItemProperty -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -ErrorAction SilentlyContinue
if ($longPaths -and $longPaths.LongPathsEnabled -eq 1) {
    Write-Check 'OK' 'long-paths' "Windows long paths are enabled (clone path: $($Repo.Length) characters)"
}
elseif ($Repo.Length -le 40) {
    Write-Check 'OK' 'long-paths' "clone path is $($Repo.Length) characters (Windows long paths are off; not needed)"
}
else {
    Write-Check 'WARN' 'long-paths' "clone path is $($Repo.Length) characters and Windows long paths are off; setup writes ~220 characters below it" 'enable long paths (admin: New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force) or clone into a shorter folder'
}

# Git (bootstrap fetches the pinned LTX-2 source; update pulls)
$git = Get-Command git -ErrorAction SilentlyContinue
if ($git) {
    Write-Check 'OK' 'git' "$((& $git.Source --version) -join ' ')"
}
else {
    Write-Check 'FAIL' 'git' 'Git is not on PATH' 'install Git for Windows and reopen the console'
}

# Base CPython 3.12 (bootstrap creates .venv from it)
$launcher = Get-Command py -ErrorAction SilentlyContinue
$base = $null
if ($launcher) {
    $base = & $launcher.Source -3.12 -I -c "import sys, platform; print('%d.%d.%d %s %s' % (*sys.version_info[:3], platform.machine(), sys.executable))" 2>$null
}
if ($base -and "$base" -match '^3\.12\.\d+ AMD64 ') {
    Write-Check 'OK' 'base-python' "CPython $("$base".Trim()) (py -3.12)"
}
elseif (-not $launcher) {
    Write-Check 'FAIL' 'base-python' "the Python launcher 'py' was not found" 'install CPython 3.12 x64, e.g. with the Python install manager: py install 3.12'
}
else {
    Write-Check 'FAIL' 'base-python' "py -3.12 found no 64-bit CPython 3.12 ('$base')" 'install CPython 3.12 x64: py install 3.12'
}

# The .venv interpreter; everything else runs inside it
$venv = $null
if (Test-Path -LiteralPath $Py -PathType Leaf) {
    $venv = & $Py -I -c "import sys, platform; print('%d.%d.%d %s' % (*sys.version_info[:3], platform.machine()))" 2>$null
}
if ($venv -and "$venv" -match '^3\.12\.\d+ AMD64$') {
    Write-Check 'OK' 'venv' "CPython $("$venv".Trim()) at .venv"
}
else {
    $why = if ($venv) { "unusable ('$venv')" } else { 'missing' }
    Write-Check 'FAIL' 'venv' ".venv is $why" "run $Bootstrap"
    Write-Check 'WARN' 'remaining' 'the other checks run inside .venv and were skipped' "run $Bootstrap, then this script again"
    exit 1
}

$doctorArgs = @('-I', '-m', 'i_am_the_director_now.doctor', '--port', $Port)
if ($Deep) { $doctorArgs += '--deep' }
& $Py @doctorArgs
$code = $LASTEXITCODE
if ($script:Failed -and $code -eq 0) { $code = 1 }
exit $code
