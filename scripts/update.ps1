#Requires -Version 7.0
<#
.SYNOPSIS
    Explicit, reversible update of this I Am the Director Now clone.

.DESCRIPTION
    Run it yourself when you want to update; the app never updates on its own.

    1. Refuses while the app (or anything else from this clone) is running, and when
       the working tree has local changes - nothing is changed then.
    2. git pull --ff-only on the current branch (never a merge or a rewrite).
    3. Prints what changed: the new commits and the areas they touch.
    4. Runs scripts\bootstrap.ps1, which re-syncs .venv from the committed locks,
       re-verifies the pinned tools and rebuilds web\dist when its sources changed.
       -Models is added only when models.lock.json changed; the dev group is kept when
       it is installed (or with -Dev).
    5. Records the step in .local\logs\update.log and prints how to roll back.

    A scene-database schema change is applied by the app at its next start, after it
    saves a backup next to the database (.local\data\state.sqlite3.v<N>-<time>.bak). The
    app deletes that backup itself once the changed database has started and passed its
    checks, so roll back only before the new version's first start.

.PARAMETER Dev
    Keep (or add) the dev dependency group (pytest, httpx, playwright) for tests.
#>
[CmdletBinding()]
param(
    [switch]$Dev
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Repo '.venv\Scripts\python.exe'
$env:GIT_TERMINAL_PROMPT = '0'

function Write-Step([string]$Message) { Write-Host "[update] $Message" }
function Stop-Update([string]$Message) {
    Write-Host "[update] $Message" -ForegroundColor Red
    exit 1
}
function Invoke-Git {
    $out = & git -C $Repo @args 2>&1
    if ($LASTEXITCODE -ne 0) { throw "git $($args -join ' ') failed: $($out -join ' ')" }
    return $out
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Stop-Update 'Git is not on PATH.' }

# 1. Nothing from this clone may be running: an update replaces files the app uses.
$prefix = $Repo.TrimEnd('\') + '\'
$running = @(Get-Process | Where-Object {
        try { $_.Path -and $_.Path.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) } catch { $false }
    })
if ($running) {
    $list = ($running | ForEach-Object { "$($_.ProcessName) (pid $($_.Id))" }) -join ', '
    Stop-Update "The app or another program from this clone is running: $list. Stop it (Ctrl+C in its console) and rerun."
}

$dirty = @(Invoke-Git status --porcelain)
if ($dirty) {
    Stop-Update ("Local changes in the clone; commit, stash or revert them first (nothing was changed):`n  " + ($dirty -join "`n  "))
}
$branch = "$(& git -C $Repo symbolic-ref --short -q HEAD)".Trim()
if (-not $branch) { Stop-Update 'HEAD is detached; check out your branch (e.g. git switch main) and rerun.' }
$upstream = "$(& git -C $Repo rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>$null)".Trim()
if (-not $upstream) { Stop-Update "Branch $branch has no upstream to update from (git branch --set-upstream-to=origin/$branch)." }

# 2. Fast-forward only.
$old = "$(Invoke-Git rev-parse HEAD)".Trim()
Write-Step "Updating $branch from $upstream (at $($old.Substring(0, 12)))"
& git -C $Repo pull --ff-only --no-rebase
if ($LASTEXITCODE -ne 0) {
    Stop-Update "git pull --ff-only failed; nothing was changed. If $branch has diverged from $upstream, reconcile it with Git first."
}
$new = "$(Invoke-Git rev-parse HEAD)".Trim()

# 3. What changed.
$modelsChanged = $false
if ($old -eq $new) {
    Write-Step 'Already up to date; re-verifying the installation.'
}
else {
    Write-Step "New commits ($($old.Substring(0, 12)) -> $($new.Substring(0, 12))):"
    Invoke-Git log --oneline --no-decorate "$old..$new" | ForEach-Object { Write-Host "  $_" }
    if (Test-Path -LiteralPath $Py -PathType Leaf) {
        # ops is stdlib-only: import it from the updated sources, whatever state .venv is in before bootstrap.
        Write-Step 'Changed areas:'
        $summary = 'import sys; sys.path.insert(0, sys.argv[1]); from i_am_the_director_now.ops import main; sys.exit(main(["changes", sys.argv[2], sys.argv[3]]))'
        & $Py -I -c $summary (Join-Path $Repo 'src') $old $new | ForEach-Object { Write-Host "  $_" }
    }
    & git -C $Repo diff --quiet $old $new -- models.lock.json
    $modelsChanged = ($LASTEXITCODE -ne 0)
    $logDir = Join-Path $Repo '.local\logs'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    Add-Content -LiteralPath (Join-Path $logDir 'update.log') -Value "$((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')) $branch $old -> $new" -Encoding utf8NoBOM
}

# 4. Bootstrap from the (new) locks, in a fresh PowerShell so an updated bootstrap.ps1 is used.
$bootArgs = @('-NoProfile', '-File', (Join-Path $Repo 'scripts\bootstrap.ps1'))
$keepDev = $Dev
if (-not $keepDev -and (Test-Path -LiteralPath $Py -PathType Leaf)) {
    & $Py -I -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pytest') else 1)" 2>$null
    $keepDev = ($LASTEXITCODE -eq 0)
}
if ($keepDev) { $bootArgs += '-Dev' }
if ($modelsChanged) {
    Write-Step 'models.lock.json changed: bootstrap fetches the changed model files (-Models).'
    $bootArgs += '-Models'
}
$pwsh = (Get-Process -Id $PID).Path
Write-Step "Running bootstrap$(if ($keepDev) { ' -Dev' })$(if ($modelsChanged) { ' -Models' })"
& $pwsh @bootArgs
$bootCode = $LASTEXITCODE

$rollback = "git -C `"$Repo`" reset --keep $old; pwsh -NoProfile -File scripts\bootstrap.ps1"
if ($bootCode -ne 0) {
    Write-Host "[update] Bootstrap failed (exit $bootCode); the code is at $($new.Substring(0, 12)). Fix the problem above and rerun scripts\update.ps1, or go back with:  $rollback" -ForegroundColor Red
    exit $bootCode
}

# 5. Done.
if ($old -ne $new) {
    Write-Step "Updated to $($new.Substring(0, 12)). Start the app with scripts\start.ps1."
    Write-Step "To roll back: $rollback"
    Write-Step 'Roll back before you start the new version: its first start may change the scene database, and an older version cannot open a changed database (no backup is kept once that start went well; update again instead).'
}
else {
    Write-Step 'Installation verified; nothing to update.'
}
