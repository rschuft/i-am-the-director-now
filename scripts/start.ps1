#Requires -Version 7.0
<#
.SYNOPSIS
    Starts I Am the Director Now on the IPv4 loopback address (127.0.0.1) only, setting it up first when needed.

.DESCRIPTION
    Runs the application with the clone-local .venv interpreter in isolated mode
    (no user site-packages, no PYTHON* environment variables).

    First it checks, locally and offline, whether the installation is missing or out of
    date (python -m i_am_the_director_now.doctor --install-check: .venv against uv.lock and
    pyproject.toml, the pinned uv, llama.cpp and FFmpeg, and web\dist against its sources).
    When everything is current it changes nothing, contacts no network and starts. Otherwise
    it runs setup first (scripts\bootstrap.ps1, without -Models: the app asks for the models
    it needs) and then starts. So a fresh clone and an update (close the app, git pull) both
    need only this script.

    Nothing is changed while the app runs: when the app already answers on the port, it says
    so, opens that app's page with -Open and exits without starting a second copy; when setup
    is needed and another program from this clone runs (the app on another port, its director
    or GPU worker), it names it and stops with nothing changed. A .venv made by
    tests\checkout_venv.py (a test clone running another checkout's packages) is never set
    up: start says what is out of date and starts as it is.

    Before launching it checks that the verified model bundles are usable and that the port
    is free; each problem is one line with its fix.

    At startup the CPU director starts at once; the GPU worker and the video model
    load when the first operation needs them (a scene start), so a first Fit or
    Generate has the GPU to itself. The console prints the
    URL when the app is ready. Ctrl+C stops the app, the director and the GPU worker;
    closing the console window ends them as well.

.PARAMETER Port
    Loopback TCP port (default 8765).

.PARAMETER Open
    Open the default browser at the app's URL once it is ready.

.PARAMETER NoOverrides
    Ignore every model override in .local\models\overrides for this run (the files stay
    in place; post-S13 L7: the video, language and image overlay, the LoRAs under overrides
    and the trained LoRAs): sets IATDN_DISABLE_OVERRIDES=all. To ignore single slots, set the variable
    yourself, e.g.  $env:IATDN_DISABLE_OVERRIDES = 'director'

.NOTES
    Test seam: when IATDN_STATE_ROOT names an absolute folder, the doctor's preflight and the
    app keep the scene database, media, logs and prompt edits in its data, media, logs and
    config subfolders instead of .local (models, tools and FFmpeg stay the clone's). An empty,
    relative or overlapping value stops the launch; unset, nothing changes.
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8765,
    [switch]$Open,
    [switch]$NoOverrides
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Repo '.venv\Scripts\python.exe'

function Stop-Start([string]$Message) {
    Write-Host "[start] $Message" -ForegroundColor Red
    exit 1
}

function Get-ClonePrograms {
    # Every running program whose file is in this clone (the app, the director's llama-server, the GPU worker, a
    # training): setup replaces files they use.
    $prefix = $Repo.TrimEnd('\') + '\'
    return @(Get-Process | Where-Object {
            try { $_.Path -and $_.Path.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) } catch { $false }
        })
}

foreach ($name in 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONHOME', 'PYTHONPATH') {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}
if ($NoOverrides) { $env:IATDN_DISABLE_OVERRIDES = 'all' }  # this process and its children only
if (Test-Path -LiteralPath 'Env:IATDN_STATE_ROOT') {
    Write-Host "[start] State root (IATDN_STATE_ROOT): $env:IATDN_STATE_ROOT"  # checked by the doctor and the app
}

function Show-Running {
    # Post-S13 MC1: the app already answers on this port (the check printed it): no second copy, nothing changed. Its
    # page opens the way a normal start opens it (-Open: the app's own --open, which finds the running copy).
    Write-Host "[start] The app is already running at http://127.0.0.1:$Port/ - not starting a second copy."
    if ($Open) {
        & $Py -I -m i_am_the_director_now --port $Port --open
    }
    exit 0
}

# 1. Is the installation current? Read-only and offline; it also finds the app already running on the port.
$setupNeeded = $true
if (Test-Path -LiteralPath $Py -PathType Leaf) {
    & $Py -I -m i_am_the_director_now.doctor --install-check --port $Port
    $check = $LASTEXITCODE
    if ($check -eq 3) { Show-Running }
    $setupNeeded = ($check -ne 0)
}
else {
    Write-Host '[start] Not installed yet (no .venv).'
}

# 2. Setup, only when needed, and never while a program from this clone runs.
if ($setupNeeded) {
    # tests\checkout_venv.py's marker (MARKER): a test clone's .venv runs another checkout's packages; setup refuses it.
    if (Test-Path -LiteralPath (Join-Path $Repo '.venv\iatdn-checkout-venv.json') -PathType Leaf) {
        Write-Host "[start] Setup is not run here: this .venv runs another checkout's packages (tests\checkout_venv.py made it for tests). Starting as it is."
    }
    else {
        $running = Get-ClonePrograms
        if ($running) {
            $list = ($running | ForEach-Object { "$($_.ProcessName) (pid $($_.Id))" }) -join ', '
            Stop-Start "Setup is needed first, but a program from this clone is running: $list. Nothing was changed. Close it (Ctrl+C in the app's console), then start again."
        }
        Write-Host '[start] Running setup first (scripts\bootstrap.ps1; it downloads no models: the app asks for the ones it needs).'
        $pwsh = (Get-Process -Id $PID).Path
        & $pwsh -NoProfile -File (Join-Path $PSScriptRoot 'bootstrap.ps1')
        if ($LASTEXITCODE -ne 0) {
            Stop-Start "Setup did not finish (exit $LASTEXITCODE). Fix the problem above, then start again."
        }
        if (-not (Test-Path -LiteralPath $Py -PathType Leaf)) {
            Stop-Start 'Setup finished without a .venv; run  pwsh -NoProfile -File scripts\doctor.ps1  to see why.'
        }
    }
}

# 3. Model bundles, the port and the scene database: one line per problem, with its fix (python -m ...doctor --preflight).
& $Py -I -m i_am_the_director_now.doctor --preflight --port $Port
if ($LASTEXITCODE -eq 3) { Show-Running }
if ($LASTEXITCODE -ne 0) {
    Stop-Start 'Not started; fix the problem above (pwsh -NoProfile -File scripts\doctor.ps1 checks everything).'
}

$appArgs = @('-I', '-m', 'i_am_the_director_now', '--port', $Port)
if ($Open) { $appArgs += '--open' }
Write-Host "[start] Starting at http://127.0.0.1:$Port/ (Ctrl+C stops the app)"
& $Py @appArgs
exit $LASTEXITCODE
