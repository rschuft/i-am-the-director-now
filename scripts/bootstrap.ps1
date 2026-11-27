#Requires -Version 7.0
<#
.SYNOPSIS
    Idempotent clone-local bootstrap for I Am the Director Now.

.DESCRIPTION
    1. Creates the clone-root CPython 3.12 virtual environment .venv/ (py -3.12 -m venv).
    2. Acquires the pinned uv executable into .local/tools/uv/ and verifies SHA-256.
    3. Syncs .venv exactly from the committed uv.lock (uv sync --locked) and runs pip check.
    4. Maintains the read-only pinned LTX-2 source checkout under .local/upstream/LTX-2.
    5. Acquires the pinned CPU llama.cpp release into .local/tools/llama/ and verifies SHA-256.
    6. Resolves the existing FFmpeg build and records it in .local/config/ffmpeg.json.
    7. Builds the browser UI into web/dist (npm ci + npm run build) when it is missing or its
       sources, lock or the Node version changed (a stamp in .local/cache/web-build.json,
       computed by python -m i_am_the_director_now.ops web-stamp; doctor reads the same stamp).
       Node.js is a build-time tool only; the npm cache stays under .local/cache/npm.
    8. Only with -Models: downloads and verifies the model bundles (see -Models).

    Pins come from components.lock.toml (non-Python components) and uv.lock (Python).
    All state stays under the clone: .venv/ and .local/ (both Git-ignored). A second run only
    re-verifies hashes and the environment. Tracked files are never modified, except uv.lock
    when the maintainer explicitly passes -Lock. No model weights are downloaded without -Models.

.PARAMETER Dev
    Also install the 'dev' dependency group (pytest, httpx) for running the test suite.

.PARAMETER Lock
    Maintainer only: re-resolve uv.lock from pyproject.toml before syncing.

.PARAMETER Models
    Download (only absent or corrupt files) and hash-verify the CPU director bundle and the
    gated LTX-2.5 bundle into .local/models/downloaded/ (post-S13 L7: the video model in
    video/ltx-2.5/<part>/, the director in language/gemma-4-E2B/; files already verified in the
    old folders ltx/ and director/ are kept there, never fetched again), update models.lock.json
    and write the read-only .local/models/bundles.json. Bundles are independent: a refused gated LTX
    download prints one actionable message while the director bundle still completes.
    Equivalent to: .venv\Scripts\python.exe -I -m i_am_the_director_now.models fetch

.PARAMETER FFmpegDir
    Directory holding ffmpeg.exe and ffprobe.exe. Overrides the recorded path and the
    components.lock.toml default; the choice is recorded for later runs.
#>
[CmdletBinding()]
param(
    [switch]$Dev,
    [switch]$Lock,
    [switch]$Models,
    [string]$FFmpegDir
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Venv = Join-Path $Repo '.venv'
$Py = Join-Path $Venv 'Scripts\python.exe'
$Local = Join-Path $Repo '.local'
$ComponentsLock = Join-Path $Repo 'components.lock.toml'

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

function Resolve-RepoPath([string]$Relative) {
    Join-Path $Repo ($Relative -replace '/', '\')
}

function Save-VerifiedDownload {
    # Downloads $Url to $Destination and verifies its SHA-256; deletes it on mismatch.
    param([string]$Url, [string]$Destination, [string]$Sha256)
    Invoke-WebRequest -Uri $Url -OutFile $Destination -UseBasicParsing
    $actual = Get-Sha256 $Destination
    if ($actual -ne $Sha256) {
        Remove-Item -LiteralPath $Destination -Force
        throw "SHA-256 mismatch for $Url`: expected $Sha256, got $actual"
    }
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

function Read-ComponentsLock {
    $json = & $Py -I -c 'import json, sys, tomllib; print(json.dumps(tomllib.load(open(sys.argv[1], "rb"))))' $ComponentsLock
    if ($LASTEXITCODE -ne 0) { throw "Cannot parse $ComponentsLock" }
    return ($json | ConvertFrom-Json)
}

function Install-Uv($Pin) {
    $dir = Resolve-RepoPath $Pin.install_dir
    $uv = Join-Path $dir 'uv.exe'
    if ((Test-Path -LiteralPath $uv -PathType Leaf) -and ((Get-Sha256 $uv) -eq $Pin.exe_sha256)) {
        Write-Step "uv $($Pin.version) present, SHA-256 verified"
        return $uv
    }
    Write-Step "Acquiring uv $($Pin.version) from $($Pin.url)"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $staging = Join-Path $dir ".staging-$PID"
    if (Test-Path -LiteralPath $staging) { Remove-Item -LiteralPath $staging -Recurse -Force }
    New-Item -ItemType Directory -Path $staging | Out-Null
    try {
        $archive = Join-Path $staging 'uv.zip'
        Save-VerifiedDownload $Pin.url $archive $Pin.archive_sha256
        $extract = Join-Path $staging 'x'
        Expand-Archive -LiteralPath $archive -DestinationPath $extract
        $exe = Join-Path $extract 'uv.exe'
        $actual = Get-Sha256 $exe
        if ($actual -ne $Pin.exe_sha256) {
            throw "uv.exe SHA-256 mismatch: expected $($Pin.exe_sha256), got $actual"
        }
        Move-Item -LiteralPath $exe -Destination $uv -Force
    }
    finally {
        Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Step "uv $($Pin.version) installed, SHA-256 verified"
    return $uv
}

function Sync-LtxSource($Pin) {
    # Read-only reference checkout of the exact pinned commit; never overwrites local edits.
    $dir = Resolve-RepoPath $Pin.source_checkout
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw 'Git was not found on PATH; it is required for the pinned LTX-2 source.'
    }
    $env:GIT_TERMINAL_PROMPT = '0'
    if (Test-Path -LiteralPath (Join-Path $dir '.git')) {
        $head = (& git -C $dir rev-parse HEAD 2>$null)
        $dirty = (& git -C $dir status --porcelain --untracked-files=no)
        if ($dirty) {
            throw "The LTX-2 checkout at $dir has local modifications; restore it or delete it and rerun."
        }
        if ("$head".Trim() -eq $Pin.commit) {
            Write-Step "LTX-2 source at $($Pin.tag) ($($Pin.commit)) verified"
            return
        }
    }
    elseif (Test-Path -LiteralPath $dir) {
        throw "$dir exists but is not a Git checkout; delete it and rerun."
    }
    else {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        Invoke-Checked git @('-C', $dir, 'init', '-q')
        Invoke-Checked git @('-C', $dir, 'remote', 'add', 'origin', $Pin.repository)
    }
    Write-Step "Fetching LTX-2 $($Pin.tag) ($($Pin.commit))"
    Invoke-Checked git @('-C', $dir, 'fetch', '-q', '--depth', '1', 'origin', $Pin.commit)
    Invoke-Checked git @('-C', $dir, 'checkout', '-q', '--detach', 'FETCH_HEAD')
    $head = "$(& git -C $dir rev-parse HEAD)".Trim()
    if ($head -ne $Pin.commit) { throw "LTX-2 checkout HEAD $head does not match pin $($Pin.commit)" }
    Write-Step "LTX-2 source checked out at $head"
}

function Test-LlamaInstall([string]$Dir, [string]$ArchiveSha256) {
    $manifest = Join-Path $Dir 'SHA256SUMS'
    if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) { return $false }
    $lines = Get-Content -LiteralPath $manifest
    if (-not $lines -or $lines[0] -ne "# archive $ArchiveSha256") { return $false }
    foreach ($line in $lines | Select-Object -Skip 1) {
        $hash, $name = $line -split '  ', 2
        $file = Join-Path $Dir $name
        if (-not (Test-Path -LiteralPath $file -PathType Leaf) -or (Get-Sha256 $file) -ne $hash) { return $false }
    }
    return $true
}

function Install-LlamaCpp($Pin) {
    $dir = Resolve-RepoPath $Pin.install_dir
    $label = "llama.cpp $($Pin.release_tag) ($($Pin.binary_build_tag), CPU x64)"
    if (Test-LlamaInstall $dir $Pin.archive_sha256) {
        Write-Step "$label present, file hashes verified"
        return
    }
    Write-Step "Acquiring $label from $($Pin.url)"
    $parent = Split-Path -Parent $dir
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    $staging = Join-Path $parent ".llama-staging-$PID"
    if (Test-Path -LiteralPath $staging) { Remove-Item -LiteralPath $staging -Recurse -Force }
    New-Item -ItemType Directory -Path $staging | Out-Null
    try {
        $archive = Join-Path $staging $Pin.asset
        Save-VerifiedDownload $Pin.url $archive $Pin.archive_sha256
        $extract = Join-Path $staging 'x'
        Expand-Archive -LiteralPath $archive -DestinationPath $extract
        if (-not (Test-Path -LiteralPath (Join-Path $extract $Pin.server) -PathType Leaf)) {
            throw "$($Pin.asset) does not contain $($Pin.server)"
        }
        # Record per-file hashes of the verified archive contents for cheap re-verification.
        $sums = @("# archive $($Pin.archive_sha256)")
        foreach ($f in Get-ChildItem -LiteralPath $extract -File -Recurse | Sort-Object FullName) {
            $sums += "$(Get-Sha256 $f.FullName)  $([IO.Path]::GetRelativePath($extract, $f.FullName))"
        }
        Set-Content -LiteralPath (Join-Path $extract 'SHA256SUMS') -Value $sums -Encoding utf8NoBOM
        if (Test-Path -LiteralPath $dir) { Remove-Item -LiteralPath $dir -Recurse -Force }
        Move-Item -LiteralPath $extract -Destination $dir
    }
    finally {
        Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Step "$label installed, SHA-256 verified"
}

function Resolve-FFmpeg($Pin, [string]$Override) {
    $stateFile = Resolve-RepoPath $Pin.state_file
    $state = $null
    if (Test-Path -LiteralPath $stateFile -PathType Leaf) {
        $state = Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json
    }
    $dir = if ($Override) { $Override } elseif ($state) { $state.dir } else { $Pin.default_dir }
    $ffmpeg = Join-Path $dir 'ffmpeg.exe'
    $ffprobe = Join-Path $dir 'ffprobe.exe'
    if (-not (Test-Path -LiteralPath $ffmpeg -PathType Leaf) -or -not (Test-Path -LiteralPath $ffprobe -PathType Leaf)) {
        throw "FFmpeg $($Pin.version) not found: expected ffmpeg.exe and ffprobe.exe in '$dir'. Install it there or rerun with -FFmpegDir <folder containing ffmpeg.exe and ffprobe.exe>."
    }
    $versionLine = "$(& $ffmpeg -hide_banner -version | Select-Object -First 1)".Trim()
    if ($versionLine -notmatch "^ffmpeg version $([regex]::Escape($Pin.version))\b") {
        throw "FFmpeg at '$dir' reports '$versionLine'; version $($Pin.version) is required."
    }
    $encoders = & $ffmpeg -hide_banner -encoders
    foreach ($enc in $Pin.required_encoders) {
        if (-not ($encoders | Select-String -Pattern "^\s*[VAS][\.A-Z]{5}\s+$([regex]::Escape($enc))\s")) {
            throw "FFmpeg at '$dir' lacks the required '$enc' encoder."
        }
    }
    $record = [ordered]@{
        dir             = $dir
        ffmpeg          = $ffmpeg
        ffprobe         = $ffprobe
        version_line    = $versionLine
        ffmpeg_sha256   = Get-Sha256 $ffmpeg
        ffprobe_sha256  = Get-Sha256 $ffprobe
        encoders        = @($Pin.required_encoders)
        matches_pinned  = $false
    }
    $record.matches_pinned = ($record.ffmpeg_sha256 -eq $Pin.ffmpeg_sha256) -and ($record.ffprobe_sha256 -eq $Pin.ffprobe_sha256)
    if (-not $record.matches_pinned) {
        Write-Warning "FFmpeg at '$dir' is version $($Pin.version) but its SHA-256 differs from components.lock.toml; recording the observed binary."
    }
    $json = $record | ConvertTo-Json
    $existing = if (Test-Path -LiteralPath $stateFile -PathType Leaf) { Get-Content -LiteralPath $stateFile -Raw } else { '' }
    if ($existing.Trim() -ne $json.Trim()) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $stateFile) | Out-Null
        Set-Content -LiteralPath $stateFile -Value $json -Encoding utf8NoBOM
        Write-Step "FFmpeg resolved and recorded: $ffmpeg"
    }
    else {
        Write-Step "FFmpeg $($Pin.version) at '$dir' verified (libx264, aac)"
    }
}

function Build-Web {
    # The build stamp (sources digest + Node version) is computed in Python so that bootstrap,
    # update and doctor share one definition (i_am_the_director_now/ops.py).
    $web = Join-Path $Repo 'web'
    $index = Join-Path $web 'dist\index.html'
    $npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
    $node = Get-Command node -ErrorAction SilentlyContinue
    if (-not $npm -or -not $node) {
        if (Test-Path -LiteralPath $index -PathType Leaf) {
            Write-Warning 'Node.js/npm not found; keeping the existing web\dist build (it may be out of date).'
            return
        }
        throw 'Node.js 24 with npm is required to build the browser UI (web\dist); install it and rerun.'
    }
    $nodeVersion = "$(& $node.Source --version)".Trim()
    & $Py -I -m i_am_the_director_now.ops web-stamp check --node $nodeVersion
    if ($LASTEXITCODE -eq 0) {
        Write-Step "Web UI build is current (Node $nodeVersion)"
        return
    }
    Write-Step "Building the web UI with Node $nodeVersion (npm ci, npm run build)"
    Invoke-Checked $npm.Source @('--prefix', $web, 'ci')
    Invoke-Checked $npm.Source @('--prefix', $web, 'run', 'build')
    if (-not (Test-Path -LiteralPath $index -PathType Leaf)) { throw "The web build did not produce $index" }
    Invoke-Checked $Py @('-I', '-m', 'i_am_the_director_now.ops', 'web-stamp', 'write', '--node', $nodeVersion)
    # The stamp file of earlier versions (a bare SHA-256) is obsolete.
    Remove-Item -LiteralPath (Join-Path $Local 'cache\web-build.sha256') -ErrorAction SilentlyContinue
    Write-Step 'Web UI built into web\dist'
}

# Keep uv and Python confined to this clone and independent of any activated environment.
foreach ($name in 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONHOME', 'PYTHONPATH') {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}
$env:UV_PROJECT_ENVIRONMENT = $Venv
$env:UV_CACHE_DIR = Join-Path $Local 'cache\uv'
$env:UV_PYTHON_DOWNLOADS = 'never'
# Git checks out the whole pinned LTX-2 repository (uv's git source under .local\cache\uv and
# the reference checkout); its deepest files are ~200 characters below the clone, so a clone in
# a deep folder needs Git's long-path support. Scoped to this process tree via Git's
# GIT_CONFIG_* environment; the user's Git configuration is not changed.
$gitConfigIndex = if ($env:GIT_CONFIG_COUNT) { [int]$env:GIT_CONFIG_COUNT } else { 0 }
Set-Item -LiteralPath "Env:GIT_CONFIG_KEY_$gitConfigIndex" -Value 'core.longpaths'
Set-Item -LiteralPath "Env:GIT_CONFIG_VALUE_$gitConfigIndex" -Value 'true'
$env:GIT_CONFIG_COUNT = "$($gitConfigIndex + 1)"
$longPaths = (Get-ItemProperty -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -ErrorAction SilentlyContinue)
if ((-not $longPaths -or $longPaths.LongPathsEnabled -ne 1) -and $Repo.Length -gt 40) {
    Write-Warning ("This clone's path is $($Repo.Length) characters long and Windows long paths are disabled; " +
        'setup writes files up to ~220 characters below the clone and may fail with "Filename too long". ' +
        'Enable long paths (as administrator: New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem ' +
        '-Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force) or clone into a shorter folder such as C:\src.')
}
# npm (build time only): cache inside the clone, no update/funding notices.
$env:npm_config_cache = Join-Path $Local 'cache\npm'
$env:npm_config_update_notifier = 'false'
$env:npm_config_fund = 'false'

Initialize-Venv
$Pins = Read-ComponentsLock
$Uv = Install-Uv $Pins.uv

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

Sync-LtxSource $Pins.ltx
Install-LlamaCpp $Pins.llama_cpp
Resolve-FFmpeg $Pins.ffmpeg $FFmpegDir
Build-Web

if ($Models) {
    Write-Step 'Fetching and verifying model bundles (director, LTX-2.5)'
    & $Py -I -m i_am_the_director_now.models fetch
    $code = $LASTEXITCODE
    if ($code -eq 3) {
        # W16c: a gated model (LTX-2.5) was refused. Not a failure of the setup: the app asks for the Hugging Face
        # sign-in and the license itself, and downloads the video model when a scene starts.
        Write-Step 'The gated LTX-2.5 video model was not downloaded (no Hugging Face access yet): the app asks for it when you start a scene.'
    } elseif ($code -ne 0) {
        Write-Step "Model bundles incomplete (exit $code); follow the message above and rerun with -Models."
        exit $code
    }
}

Write-Step 'Bootstrap complete.'
