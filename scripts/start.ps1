#Requires -Version 7.0
<#
.SYNOPSIS
    Starts I Am the Director Now on the IPv4 loopback address (127.0.0.1) only.

.DESCRIPTION
    Runs the application with the clone-local .venv interpreter in isolated mode
    (no user site-packages, no PYTHON* environment variables). It never installs,
    updates or downloads anything; scripts\bootstrap.ps1 does that, and
    scripts\update.ps1 updates explicitly.

    Before launching it checks that the environment, the browser build (web\dist)
    and the verified model bundles are present and that the port is free; each
    problem is one line naming the script that fixes it. When the app is already
    running on the port, it says so, opens that app's page with -Open and exits
    without starting a second copy.

    At startup the CPU director starts at once and the GPU worker loads in the
    background so the first scene does not pay
    for it (-NoWarmup defers the worker to the first scene). The console prints the
    URL when the app is ready. Ctrl+C stops the app, the director and the GPU worker;
    closing the console window ends them as well.

.PARAMETER Port
    Loopback TCP port (default 8765).

.PARAMETER Open
    Open the default browser at the app's URL once it is ready.

.PARAMETER NoWarmup
    Do not start the GPU worker at startup; the first scene starts it.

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
    [switch]$NoWarmup,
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

if (-not (Test-Path -LiteralPath $Py -PathType Leaf)) {
    Stop-Start "Not installed yet (no .venv): run  pwsh -NoProfile -File scripts\bootstrap.ps1 -Models  in $Repo"
}
if (-not (Test-Path -LiteralPath (Join-Path $Repo 'web\dist\index.html') -PathType Leaf)) {
    Stop-Start "The browser UI is not built (web\dist is missing): run  pwsh -NoProfile -File scripts\bootstrap.ps1  (it needs Node.js 24)"
}

foreach ($name in 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONHOME', 'PYTHONPATH') {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}
if ($NoOverrides) { $env:IATDN_DISABLE_OVERRIDES = 'all' }  # this process and its children only
if (Test-Path -LiteralPath 'Env:IATDN_STATE_ROOT') {
    Write-Host "[start] State root (IATDN_STATE_ROOT): $env:IATDN_STATE_ROOT"  # checked by the doctor and the app
}

# Model bundles and the port: one line per problem, with its fix (python -m ...doctor --preflight).
& $Py -I -m i_am_the_director_now.doctor --preflight --port $Port
if ($LASTEXITCODE -eq 3) {
    # Post-S13 MC1: the app already answers on this port (the preflight printed it): no second copy. Its page opens
    # the way a normal start opens it (-Open: the app's own --open, which finds the running copy and opens it).
    Write-Host "[start] The app is already running at http://127.0.0.1:$Port/ - not starting a second copy."
    if ($Open) {
        & $Py -I -m i_am_the_director_now --port $Port --open
    }
    exit 0
}
if ($LASTEXITCODE -ne 0) {
    Stop-Start 'Not started; fix the problem above (pwsh -NoProfile -File scripts\doctor.ps1 checks everything).'
}

$appArgs = @('-I', '-m', 'i_am_the_director_now', '--port', $Port)
if ($Open) { $appArgs += '--open' }
if ($NoWarmup) { $appArgs += '--no-warmup' }
Write-Host "[start] Starting at http://127.0.0.1:$Port/ (Ctrl+C stops the app)"
& $Py @appArgs
exit $LASTEXITCODE
