#Requires -Version 7.0
<#
.SYNOPSIS
    Idempotent clone-local setup for I Am the Director Now.

.DESCRIPTION
    scripts\start.ps1 runs this setup by itself when the installation is missing or out of
    date (never with -Models: the app offers the model downloads it needs). Run it yourself
    for the options below.

    0. Checks every prerequisite before it changes or downloads anything: CPython 3.12 (x64)
       through the Python launcher 'py' when .venv must be created, Git, and Node.js 24 with
       npm when the page must be built (web\dist missing or older than its sources). Each
       missing one is named in one message, and nothing is changed.
    1. Creates the clone-root CPython 3.12 virtual environment .venv/ (py -3.12 -m venv).
    2. Acquires the pinned uv executable into .local/tools/uv/ and verifies SHA-256.
    3. Syncs .venv exactly from the committed uv.lock (uv sync --locked) when it differs from it,
       and runs pip check. The dev dependency group (the test tools) stays when it is installed.
    4. Maintains the read-only pinned LTX-2 source checkout under .local/upstream/LTX-2.
    5. Acquires the pinned CPU llama.cpp release into .local/tools/llama/ and verifies SHA-256.
    6. Resolves FFmpeg (an existing build of the pinned version, else the pinned archive downloaded
       and verified into .local/tools/ffmpeg) and records it in .local/config/ffmpeg.json.
    7. Builds the browser UI into web/dist (npm ci + npm run build) when it is missing or its
       sources, lock or the Node version changed (a stamp in .local/cache/web-build.json,
       computed by python -m i_am_the_director_now.ops web-stamp; doctor reads the same stamp).
       Node.js is a build-time tool only; the npm cache stays under .local/cache/npm.
    8. Only with -Models: downloads and verifies the model bundles (see -Models).
    9. When a step changed something, runs scripts\doctor.ps1 (read-only) and shows its report.

    Pins come from components.lock.toml (non-Python components) and uv.lock (Python).
    All state stays under the clone: .venv/ and .local/ (both Git-ignored). A second run only
    re-verifies hashes and the environment. Tracked files are never modified, except uv.lock
    when the maintainer explicitly passes -Lock. No model weights are downloaded without -Models.

    A .venv made by tests\checkout_venv.py (a test clone that runs another checkout's packages)
    is left alone: the setup refuses there and changes nothing.

.PARAMETER Dev
    Also install the 'dev' dependency group (pytest, httpx) for running the test suite. Without it
    the group is kept when it is installed already.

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
    Directory holding ffmpeg.exe and ffprobe.exe. Overrides the recorded path, the downloaded
    build and the components.lock.toml default; the choice is recorded for later runs.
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
# ops is stdlib-only: run it from this clone's src with whichever Python 3.12 there is (also before .venv exists).
$OpsFromSrc = 'import sys; sys.path.insert(0, sys.argv[1]); from i_am_the_director_now.ops import main; sys.exit(main(sys.argv[2:]))'
$script:Changed = $false  # a step changed the installation: the doctor checks it at the end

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

function Test-Python312([string]$Version) {
    return [bool]($Version -and $Version -match '^3\.12\.\d+ AMD64$')
}

function Get-VenvVersion {
    # The CPython version of a usable .venv (64-bit 3.12), else $null.
    if (-not (Test-Path -LiteralPath $Py -PathType Leaf)) { return $null }
    $v = Get-PythonVersion $Py
    if (Test-Python312 $v) { return $v }
    return $null
}

function Find-BasePython {
    # The 64-bit CPython 3.12 that 'py -3.12' resolves, else $null.
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) { return $null }
    $base = (& py -3.12 -I -c 'import sys; print(sys.executable)' 2>$null)
    if ($LASTEXITCODE -ne 0 -or -not $base) { return $null }
    $base = "$base".Trim()
    if (Test-Python312 (Get-PythonVersion $base)) { return $base }
    return $null
}

function Test-WebCurrent([string]$Python) {
    # Whether web\dist is built from the current sources, whatever Node built it ($null: no Python to tell).
    if (-not (Test-Path -LiteralPath (Join-Path $Repo 'web\dist\index.html') -PathType Leaf)) { return $false }
    if (-not $Python) { return $null }
    & $Python -I -c $OpsFromSrc (Join-Path $Repo 'src') web-stamp check --repo $Repo | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Assert-Prerequisites {
    # Every prerequisite, before anything is changed or downloaded; returns the base Python when .venv must be made.
    $missing = @()
    $base = $null
    $venvVersion = Get-VenvVersion
    if (-not $venvVersion) {
        $base = Find-BasePython
        if (-not $base) {
            $missing += "64-bit CPython 3.12 through the Python launcher 'py' (to create .venv): install it, for example with the Python install manager: py install 3.12"
        }
    }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        $missing += 'Git (for the pinned LTX-2 source): install Git for Windows'
    }
    $python = if ($venvVersion) { $Py } else { $base }
    $webCurrent = Test-WebCurrent $python
    $haveNode = (Get-Command npm.cmd -ErrorAction SilentlyContinue) -and (Get-Command node -ErrorAction SilentlyContinue)
    if ($webCurrent -eq $false -and -not $haveNode) {
        $missing += 'Node.js 24 with npm (to build the page, web\dist, which is missing or older than its sources): install it'
    }
    if ($missing) {
        Write-Host '[bootstrap] Setup needs these first; nothing was changed or downloaded:' -ForegroundColor Red
        foreach ($item in $missing) { Write-Host "[bootstrap]   - $item" -ForegroundColor Red }
        Write-Host '[bootstrap] Install them, open a new console and run setup again (scripts\start.ps1 runs it).' -ForegroundColor Red
        exit 1
    }
    return $base
}

function Initialize-Venv([string]$Base) {
    if (Test-Path -LiteralPath $Py -PathType Leaf) {
        $v = Get-PythonVersion $Py
        if (Test-Python312 $v) {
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
    if (-not $Base) { $Base = Find-BasePython }  # .venv was usable when the prerequisites were checked
    if (-not $Base) { throw "'py -3.12' did not resolve a 64-bit CPython 3.12 interpreter. Install CPython 3.12 (x64) and rerun." }
    Write-Step "Creating .venv with base CPython $(Get-PythonVersion $Base) ($Base)"
    Invoke-Checked $Base @('-I', '-m', 'venv', $Venv)
    if (-not (Test-Python312 (Get-PythonVersion $Py))) { throw "The new .venv interpreter is not 64-bit CPython 3.12 ($Py)." }
    $script:Changed = $true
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
    $script:Changed = $true
    return $uv
}

function Sync-LtxSource($Pin) {
    # Read-only reference checkout of the exact pinned commit; never overwrites local edits.
    $dir = Resolve-RepoPath $Pin.source_checkout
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
    $script:Changed = $true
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
    $script:Changed = $true
}

function Resolve-FFmpeg($Pin, [string]$Override) {
    # W17: an existing FFmpeg of the pinned version with the required encoders (-FFmpegDir, the recorded folder,
    # .local\tools\ffmpeg, the pinned default_dir, PATH), else the pinned archive downloaded, verified and its two
    # binaries verified against their pins before they run (i_am_the_director_now/media/ffmpeg_setup.py).
    $record = Resolve-RepoPath $Pin.state_file
    $before = if (Test-Path -LiteralPath $record -PathType Leaf) { Get-Content -LiteralPath $record -Raw } else { $null }
    $ffmpegArgs = @('-I', '-m', 'i_am_the_director_now.media.ffmpeg_setup', '--repo', $Repo)
    if ($Override) { $ffmpegArgs += @('--dir', $Override) }
    & $Py @ffmpegArgs
    if ($LASTEXITCODE -ne 0) {
        throw "FFmpeg could not be set up (see the message above). Rerun with -FFmpegDir <folder containing ffmpeg.exe and ffprobe.exe> to use another build."
    }
    $after = if (Test-Path -LiteralPath $record -PathType Leaf) { Get-Content -LiteralPath $record -Raw } else { $null }
    if ($after -ne $before) { $script:Changed = $true }
}

function Build-Web {
    # The build stamp (sources digest + Node version) is computed in Python so that bootstrap,
    # start and doctor share one definition (i_am_the_director_now/ops.py).
    $web = Join-Path $Repo 'web'
    $index = Join-Path $web 'dist\index.html'
    $npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
    $node = Get-Command node -ErrorAction SilentlyContinue
    if (-not $npm -or -not $node) {
        # The prerequisites found the page current (built from the current sources); there is no Node to rebuild with.
        Write-Step 'Web UI build is current (Node.js is not installed; it is needed only when the page changes)'
        return
    }
    $nodeVersion = "$(& $node.Source --version)".Trim()
    & $Py -I -m i_am_the_director_now.ops web-stamp check --node $nodeVersion --repo $Repo
    if ($LASTEXITCODE -eq 0) {
        Write-Step "Web UI build is current (Node $nodeVersion)"
        return
    }
    Write-Step "Building the web UI with Node $nodeVersion (npm ci, npm run build)"
    Invoke-Checked $npm.Source @('--prefix', $web, 'ci')
    Invoke-Checked $npm.Source @('--prefix', $web, 'run', 'build')
    if (-not (Test-Path -LiteralPath $index -PathType Leaf)) { throw "The web build did not produce $index" }
    Invoke-Checked $Py @('-I', '-m', 'i_am_the_director_now.ops', 'web-stamp', 'write', '--node', $nodeVersion, '--repo', $Repo)
    # The stamp file of earlier versions (a bare SHA-256) is obsolete.
    Remove-Item -LiteralPath (Join-Path $Local 'cache\web-build.sha256') -ErrorAction SilentlyContinue
    Write-Step 'Web UI built into web\dist'
    $script:Changed = $true
}

# A test clone's .venv (tests\checkout_venv.py, its marker file MARKER) runs another checkout's packages: a sync would
# install into it and downloads would follow. Setup never touches it.
if (Test-Path -LiteralPath (Join-Path $Venv 'iatdn-checkout-venv.json') -PathType Leaf) {
    Write-Host ("[bootstrap] This .venv runs another checkout's packages (tests\checkout_venv.py made it for tests): " +
        'setup leaves it alone and changed nothing. To install this clone on its own, delete .venv and run setup again.') -ForegroundColor Red
    exit 1
}

# Keep uv and Python confined to this clone and independent of any activated environment.
foreach ($name in 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONHOME', 'PYTHONPATH') {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}

$BasePython = Assert-Prerequisites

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

# The test tools (the dev group) stay when .venv has them: a setup run by start.ps1 must not remove them.
$keepDev = [bool]$Dev
if (-not $keepDev -and (Get-VenvVersion)) {
    & $Py -I -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pytest') else 1)" 2>$null
    $keepDev = ($LASTEXITCODE -eq 0)
}

Initialize-Venv $BasePython
$Pins = Read-ComponentsLock
$Uv = Install-Uv $Pins.uv

$uvCommon = @('--no-managed-python', '--python', $Py, '--project', $Repo)
if ($Lock) {
    Write-Step 'Re-resolving uv.lock (maintainer -Lock)'
    Invoke-Checked $Uv (@('lock') + $uvCommon)
    $script:Changed = $true
}

$groupArgs = if ($keepDev) { @() } else { @('--no-dev') }
$groupText = if ($keepDev) { 'with' } else { 'without' }
& $Uv @(@('sync', '--locked', '--check', '--offline') + $uvCommon + $groupArgs) *> $null
if ($LASTEXITCODE -eq 0) {
    Write-Step ".venv matches uv.lock ($groupText dev group)"
}
else {
    Write-Step "Syncing .venv from uv.lock ($groupText dev group)"
    Invoke-Checked $Uv (@('sync', '--locked') + $uvCommon + $groupArgs)
    $script:Changed = $true
}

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
    $script:Changed = $true
    if ($code -eq 3) {
        # W16c: a gated model (LTX-2.5) was refused. Not a failure of the setup: the app asks for the Hugging Face
        # sign-in and the license itself, and downloads the video model when a scene starts.
        Write-Step 'The gated LTX-2.5 video model was not downloaded (no Hugging Face access yet): the app asks for it when you start a scene.'
    } elseif ($code -ne 0) {
        # W17: not fatal either. The app starts without a model that is missing and asks to download it when an
        # operation first needs it (the director: a direction, a scene start or a caption).
        Write-Step "Model bundles incomplete (exit $code; see the message above). The app asks to download what is missing when it is first needed; or rerun with -Models."
    }
}

Write-Step 'Bootstrap complete.'
if ($script:Changed) {
    Write-Step 'The installation changed; the doctor checks it (read-only):'
    & (Join-Path $PSScriptRoot 'doctor.ps1')
    if ($LASTEXITCODE -ne 0) {
        Write-Step 'The doctor reports a problem above (FAIL): its fix says what to do. The setup steps themselves are done.'
    }
}
else {
    Write-Step 'Nothing needed changing.'
}
exit 0
