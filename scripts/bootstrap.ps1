#Requires -Version 7.0
<#
.SYNOPSIS
    Idempotent clone-local bootstrap for I Am the Director Now.

.DESCRIPTION
    1. Acquires the pinned uv executable into .local/tools/uv/ and verifies SHA-256.
    2. Creates the clone-root CPython 3.12 virtual environment .venv/ (py -3.12 -m venv).
    3. Syncs .venv exactly from the committed uv.lock (uv sync --locked).
    4. Runs pip check.

    All state stays under the clone: .venv/ and .local/ (both Git-ignored). A second run
    re-verifies the uv hash and the environment and changes nothing. Tracked files are never
    modified, except uv.lock when the maintainer explicitly passes -Lock.

.PARAMETER Dev
    Also install the 'dev' dependency group (pytest, httpx) for running the test suite.

.PARAMETER Lock
    Maintainer only: re-resolve uv.lock from pyproject.toml before syncing.
#>
[CmdletBinding()]
param(
    [switch]$Dev,
    [switch]$Lock
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# Pinned uv release (docs/dependency-pins.json build_pins.uv).
# Archive SHA-256 source: the official release asset
#   https://github.com/astral-sh/uv/releases/download/0.13.8/uv-x86_64-pc-windows-msvc.zip.sha256
# which matches the GitHub release API asset digest for uv-x86_64-pc-windows-msvc.zip.
# The uv.exe SHA-256 was computed from the archive after it verified against that checksum.
$UvVersion = '0.13.8'
$UvArchiveName = 'uv-x86_64-pc-windows-msvc.zip'
$UvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/$UvArchiveName"
$UvArchiveSha256 = '529e78a9cec6cd7e3e014f7ecd8bda0c113969d4ed0f2efeedb85c30943325b8'
$UvExeSha256 = '03fa174894b9d0cbe08762d40d1c2c64d10e875bd56f1a1e334ee1e00d60cdbe'

$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Venv = Join-Path $Repo '.venv'
$Py = Join-Path $Venv 'Scripts\python.exe'
$Local = Join-Path $Repo '.local'
$UvDir = Join-Path $Local 'tools\uv'
$Uv = Join-Path $UvDir 'uv.exe'

function Write-Step([string]$Message) {
    Write-Host "[bootstrap] $Message"
}

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $Exe $($Arguments -join ' ')"
    }
}

function Get-Sha256([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Install-Uv {
    if ((Test-Path -LiteralPath $Uv -PathType Leaf) -and ((Get-Sha256 $Uv) -eq $UvExeSha256)) {
        Write-Step "uv $UvVersion present, SHA-256 verified: $Uv"
        return
    }
    Write-Step "Acquiring uv $UvVersion from $UvUrl"
    New-Item -ItemType Directory -Force -Path $UvDir | Out-Null
    $staging = Join-Path $UvDir ".staging-$PID"
    if (Test-Path -LiteralPath $staging) { Remove-Item -LiteralPath $staging -Recurse -Force }
    New-Item -ItemType Directory -Path $staging | Out-Null
    try {
        $archive = Join-Path $staging $UvArchiveName
        Invoke-WebRequest -Uri $UvUrl -OutFile $archive -UseBasicParsing
        $actual = Get-Sha256 $archive
        if ($actual -ne $UvArchiveSha256) {
            throw "uv archive SHA-256 mismatch: expected $UvArchiveSha256, got $actual"
        }
        $extract = Join-Path $staging 'x'
        Expand-Archive -LiteralPath $archive -DestinationPath $extract
        $exe = Join-Path $extract 'uv.exe'
        $actual = Get-Sha256 $exe
        if ($actual -ne $UvExeSha256) {
            throw "uv.exe SHA-256 mismatch: expected $UvExeSha256, got $actual"
        }
        Move-Item -LiteralPath $exe -Destination $Uv -Force
    }
    finally {
        Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Step "uv $UvVersion installed, SHA-256 verified: $Uv"
}

function Get-PythonVersion([string]$Exe) {
    $v = & $Exe -I -c "import sys, platform; print('%d.%d.%d %s' % (*sys.version_info[:3], platform.machine()))"
    if ($LASTEXITCODE -ne 0) { return $null }
    return "$v".Trim()
}

function Assert-Python312([string]$Exe, [string]$What) {
    $v = Get-PythonVersion $Exe
    if (-not $v -or $v -notmatch '^3\.12\.\d+ AMD64$') {
        throw "$What must be 64-bit CPython 3.12 (found '$v' at $Exe)."
    }
    return $v
}

function Initialize-Venv {
    if (Test-Path -LiteralPath $Py -PathType Leaf) {
        $v = Get-PythonVersion $Py
        if ($v -and $v -match '^3\.12\.\d+ AMD64$') {
            Write-Step "Existing .venv uses CPython $v"
            return
        }
        Write-Step "Existing .venv is unusable ('$v'); recreating it"
        Remove-Item -LiteralPath $Venv -Recurse -Force
    }
    elseif (Test-Path -LiteralPath $Venv) {
        Write-Step 'Existing .venv has no interpreter; recreating it'
        Remove-Item -LiteralPath $Venv -Recurse -Force
    }

    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw "The Python launcher 'py' was not found. Install CPython 3.12 (x64) and rerun."
    }
    $base = (& py -3.12 -I -c 'import sys; print(sys.executable)')
    if ($LASTEXITCODE -ne 0 -or -not $base) {
        throw "'py -3.12' did not resolve a CPython 3.12 interpreter. Install CPython 3.12 (x64) and rerun."
    }
    $base = "$base".Trim()
    $v = Assert-Python312 $base 'The base interpreter'
    Write-Step "Creating .venv with base CPython $v ($base)"
    Invoke-Checked $base @('-I', '-m', 'venv', $Venv)
    Assert-Python312 $Py 'The new .venv interpreter' | Out-Null
}

# Keep uv and Python confined to this clone and independent of any activated environment.
foreach ($name in 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONHOME', 'PYTHONPATH') {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}
$env:UV_PROJECT_ENVIRONMENT = $Venv
$env:UV_CACHE_DIR = Join-Path $Local 'cache\uv'
$env:UV_PYTHON_DOWNLOADS = 'never'

Install-Uv
Initialize-Venv

$uvCommon = @('--no-managed-python', '--python', $Py, '--project', $Repo)
if ($Lock) {
    Write-Step 'Re-resolving uv.lock (maintainer -Lock)'
    Invoke-Checked $Uv (@('lock') + $uvCommon)
}

$syncArgs = @('sync', '--locked') + $uvCommon
if (-not $Dev) { $syncArgs += '--no-dev' }
Write-Step "Syncing .venv from uv.lock ($(if ($Dev) { 'with' } else { 'without' }) dev group)"
Invoke-Checked $Uv $syncArgs

Write-Step 'Running pip check'
Invoke-Checked $Py @('-I', '-m', 'pip', 'check')

Write-Step 'Bootstrap complete.'
