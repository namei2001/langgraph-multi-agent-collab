<#
.SYNOPSIS
    Lightweight watchdog: probe the backend every few minutes and relaunch it
    when the port is free.

.DESCRIPTION
    The LangGraphCollabBackend task only fires at logon. Anything that kills the
    backend AFTER logon - a console teardown on an old console-bound build, a
    manual Stop-Process, an OOM kill - leaves the port empty until the next logon.
    This script closes that window by polling http://127.0.0.1:<Port>/health.

    It is intentionally conservative. A watchdog that restarts too eagerly is
    worse than none at all: it can mask a broken backend as a healthy one, fight
    the scheduler, or spin. Three independent guards prevent that:

      1. An exclusive lock file (FileShare None). Two overlapping runs cannot
         both decide to launch; the second one exits immediately.
      2. A cooldown plus exponential backoff, persisted in a state file. A
         backend that dies seconds after every launch is NOT relaunched in a
         tight loop; the interval grows 2 -> 5 -> 10 -> 20 -> 30 minutes.
      3. A circuit breaker. After -FailureThreshold consecutive launch failures
         the watchdog goes SUSPENDED and stops launching until it sees one
         healthy probe again (which also resets the counters). A permanently
         broken checkout therefore costs one log line every 5 minutes instead
         of a restart storm.

    A port that IS listening but whose /health does not answer is reported, not
    killed. Something half-broken may still be serving other routes, and only
    the operator knows whether that is better than downtime.

.PARAMETER Port
    Port the backend is expected to listen on. Default 8000.

.PARAMETER FailureThreshold
    Consecutive launch failures before the watchdog suspends. Default 5.

.PARAMETER CooldownMinutes
    Minimum gap between two launch attempts. Default 3.

.PARAMETER HealthTimeoutSeconds
    Timeout for the /health request. Default 3.

.PARAMETER StartWaitSeconds
    How long to wait for /health after launching before declaring the launch a
    failure. Default 60.

.PARAMETER TaskName
    Scheduled task the watchdog starts. Default LangGraphCollabBackend.

.PARAMETER IgnoreCooldown
    Skip the cooldown/backoff check. For manual runs and for the very first
    launch after a reboot. Still respects the lock and the circuit breaker.

.EXAMPLE
    powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File service\watchdog-backend.ps1

.EXAMPLE
    powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File service\watchdog-backend.ps1 -IgnoreCooldown

.NOTES
    This file must keep its UTF-8 BOM (Windows PowerShell 5.1 reads BOM-less
    files as ANSI and fails on the Chinese text below).

    Exit codes: 0 = nothing to do or handled successfully, 1 = a launch was
    attempted and failed, 2 = locked out (another instance is running),
    3 = suspended (circuit breaker open).
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [int]$FailureThreshold = 5,
    [int]$CooldownMinutes = 3,
    [int]$HealthTimeoutSeconds = 3,
    [int]$StartWaitSeconds = 60,
    [string]$TaskName = 'LangGraphCollabBackend',
    [switch]$IgnoreCooldown
)

$ErrorActionPreference = 'Continue'

# ---- paths, derived from this script's location ------------------------------
$ServiceDir = $PSScriptRoot
if (-not $ServiceDir) { $ServiceDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
$BackendDir = Split-Path -Parent $ServiceDir
$LogDir     = Join-Path $BackendDir 'logs'
$Launcher   = Join-Path $ServiceDir 'run-backend.cmd'
$HiddenHost = Join-Path $ServiceDir 'run-hidden.vbs'

if (-not (Test-Path -LiteralPath $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

$LockPath     = Join-Path $LogDir 'watchdog.lock'
$StatePath    = Join-Path $LogDir 'watchdog-state.json'
$LifecycleLog = Join-Path $LogDir 'lifecycle.jsonl'
$WatchdogLog  = Join-Path $LogDir 'watchdog.log'

# Backoff ladder, in minutes. Index 0 is used after the first failed launch.
$BackoffLadder = @(2, 5, 10, 20, 30)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

function Write-Lifecycle {
    param(
        [Parameter(Mandatory)][string]$Event,
        [string]$Detail = '',
        $Code = $null,
        # NOT $Pid: that name is an automatic read-only PowerShell variable
        # holding the host process id, and binding to it throws at runtime.
        $ProcessId = $null
    )
    # One JSON object per line. Field types are fixed so a consumer can parse the
    # file as a stream: every value is a string except the two nullable ones
    # (code/pid stay null when unknown rather than becoming "").
    $entry = [ordered]@{
        ts     = (Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz')
        source = 'watchdog'
        event  = $Event
        pid    = $ProcessId
        port   = $Port
        code   = $Code
        detail = $Detail
    }
    $line = ($entry | ConvertTo-Json -Compress)
    try {
        Add-Content -LiteralPath $LifecycleLog -Value $line -Encoding UTF8 -ErrorAction Stop
    } catch {
        # Observability must never be the reason a recovery does not happen.
    }
}

function Write-WatchdogLog {
    param([Parameter(Mandatory)][string]$Message)
    $stamp = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
    try {
        Add-Content -LiteralPath $WatchdogLog -Value "[watchdog] $stamp $Message" -Encoding UTF8 -ErrorAction Stop
    } catch { }
}

function New-State {
    # A PSCustomObject (not an ordered dictionary): ConvertFrom-Json also yields
    # PSCustomObject, so both the fresh path and the loaded path must have the
    # same shape or the property assignments below throw on one of them.
    return [pscustomobject]@{
        v                   = 1
        consecutiveFailures = 0
        lastLaunchAt       = $null
        backoffMinutes     = 0
        suspended          = $false
        suspendedAt        = $null
        lastProbeAt        = $null
        lastProbeStatus    = 'unknown'
    }
}

function Read-State {
    $default = New-State
    if (-not (Test-Path -LiteralPath $StatePath)) { return $default }
    try {
        $raw = Get-Content -LiteralPath $StatePath -Raw -Encoding UTF8 -ErrorAction Stop
        if (-not $raw -or -not $raw.Trim()) { return $default }
        $obj = $raw | ConvertFrom-Json -ErrorAction Stop
        foreach ($k in @($default.PSObject.Properties.Name)) {
            if ($null -eq $obj.PSObject.Properties[$k]) {
                $obj | Add-Member -NotePropertyName $k -NotePropertyValue $default.$k -Force
            }
        }
        return $obj
    } catch {
        # A corrupt state file must not wedge the watchdog: start clean.
        Write-WatchdogLog "state file unreadable, resetting: $($_.Exception.Message)"
        return $default
    }
}

function Save-State {
    param([Parameter(Mandatory)]$State)
    # Write-then-replace: a crash mid-write must not leave a truncated JSON that
    # the next run then has to treat as corrupt.
    $tmp = "$StatePath.tmp"
    try {
        ($State | ConvertTo-Json -Depth 5) | Set-Content -LiteralPath $tmp -Encoding UTF8 -ErrorAction Stop
        Move-Item -LiteralPath $tmp -Destination $StatePath -Force -ErrorAction Stop
    } catch {
        Write-WatchdogLog "state file write failed: $($_.Exception.Message)"
        try { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue } catch { }
    }
}

function Test-PortListening {
    # A TCP connect is the cheapest honest test: it proves something accepted the
    # connection on that port, regardless of which process owns it.
    $client = $null
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $async = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne(1000)) { return $false }
        $client.EndConnect($async)
        return $true
    } catch {
        return $false
    } finally {
        if ($client) { try { $client.Close() } catch { } }
    }
}

function Test-Health {
    # Returns @{ ok = $bool; detail = '...' }. Never throws.
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec $HealthTimeoutSeconds -ErrorAction Stop
        $status = [string]$h.status
        if ($status -eq 'healthy') {
            return @{ ok = $true; detail = "status=$status models_ready=$($h.models_ready)" }
        }
        # Reachable but degraded: this is NOT a launch condition. Report it and
        # let the operator decide; restarting would hide the real cause.
        return @{ ok = $false; detail = "status=$status (degraded, not restarting)" }
    } catch {
        return @{ ok = $false; detail = $_.Exception.Message }
    }
}

function Get-ListenerPid {
    $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if (-not $conns) { return $null }
    return ($conns | Select-Object -First 1).OwningProcess
}

# ---------------------------------------------------------------------------
# single instance: exclusive lock on a byte range
# ---------------------------------------------------------------------------

$lockStream = $null
try {
    $lockStream = [System.IO.File]::Open(
        $LockPath,
        [System.IO.FileMode]::OpenOrCreate,
        [System.IO.FileAccess]::ReadWrite,
        [System.IO.FileShare]::None
    )
} catch [System.IO.IOException] {
    # Another instance holds the lock. Silence is correct here: a log line every
    # 5 minutes saying "someone else is running" is noise, not signal.
    exit 2
} catch {
    # Lock file unusable for some other reason (permissions, AV). Do NOT run
    # unguarded - that is exactly the multi-instance case the lock exists for.
    Write-WatchdogLog "lock open failed, refusing to run: $($_.Exception.Message)"
    exit 2
}

try {
    $state = Read-State
    $now = Get-Date

    # ---- probe ------------------------------------------------------------
    $listening = Test-PortListening
    $health = $null
    if ($listening) { $health = Test-Health }

    $state.lastProbeAt = $now.ToString('yyyy-MM-ddTHH:mm:sszzz')

    if ($listening -and $health.ok) {
        $state.lastProbeStatus = 'healthy'
        if ($state.consecutiveFailures -ne 0 -or $state.suspended -or $state.backoffMinutes -ne 0) {
            # A good probe is the only thing that clears the breaker, and it
            # clears everything: backoff that survives recovery would punish the
            # next unrelated incident.
            $state.consecutiveFailures = 0
            $state.backoffMinutes = 0
            $state.suspended = $false
            $state.suspendedAt = $null
            Write-WatchdogLog "healthy again, counters reset"
            Write-Lifecycle -Event 'recovered' -Detail $health.detail
        }
        Save-State $state
        exit 0
    }

    if ($listening -and -not $health.ok) {
        # Port taken, health not answering. Could be a slow start (just launched)
        # or a wedged process. Only report; never kill - see .DESCRIPTION.
        $state.lastProbeStatus = 'unhealthy'
        Save-State $state
        Write-WatchdogLog "port $Port is listening but /health failed: $($health.detail)"
        Write-Lifecycle -Event 'health_unreachable' -Detail $health.detail -ProcessId (Get-ListenerPid)
        exit 0
    }

    # ---- port is free: this is the recovery path --------------------------
    $state.lastProbeStatus = 'down'

    if ($state.suspended) {
        Save-State $state
        Write-WatchdogLog "suspended after $($state.consecutiveFailures) failed launches; waiting for a healthy probe"
        Write-Lifecycle -Event 'restart_suppressed_suspended' -Detail "failures=$($state.consecutiveFailures) since=$($state.suspendedAt)"
        exit 3
    }

    if (-not $IgnoreCooldown) {
        if ($state.lastLaunchAt) {
            $last = [datetime]::Parse($state.lastLaunchAt, [System.Globalization.CultureInfo]::InvariantCulture)
            $waitMinutes = [Math]::Max($CooldownMinutes, [int]$state.backoffMinutes)
            $elapsed = ($now - $last).TotalMinutes
            if ($elapsed -lt $waitMinutes) {
                Save-State $state
                Write-WatchdogLog ("launch suppressed: {0:N1} of {1} minutes elapsed" -f $elapsed, $waitMinutes)
                Write-Lifecycle -Event 'restart_suppressed_backoff' -Detail ("elapsed={0:N1}m wait={1}m" -f $elapsed, $waitMinutes)
                exit 0
            }
        }
    }

    # ---- launch -----------------------------------------------------------
    # Re-check right before launching: between the probe above and this line is
    # the window where another actor could have started the backend. The
    # launcher re-checks too, but failing here keeps lifecycle.jsonl honest.
    if (Test-PortListening) {
        Save-State $state
        Write-WatchdogLog "port $Port became occupied during this run, not launching"
        Write-Lifecycle -Event 'restart_skipped_port_taken'
        exit 0
    }

    if (-not (Test-Path -LiteralPath $Launcher) -or -not (Test-Path -LiteralPath $HiddenHost)) {
        $state.consecutiveFailures = [int]$state.consecutiveFailures + 1
        if ($state.consecutiveFailures -ge $FailureThreshold) {
            $state.suspended = $true
            $state.suspendedAt = $now.ToString('yyyy-MM-ddTHH:mm:sszzz')
        }
        Save-State $state
        Write-WatchdogLog "launcher missing: $Launcher"
        Write-Lifecycle -Event 'launch_failed' -Detail "launcher not found"
        exit 1
    }

    $state.lastLaunchAt = $now.ToString('yyyy-MM-ddTHH:mm:sszzz')
    $state.lastProbeStatus = 'launching'
    Save-State $state

    Write-WatchdogLog "port $Port free, launching $Launcher"
    Write-Lifecycle -Event 'restart_launching' -Detail "task=$TaskName"

    try {
        # Route through the same GUI-subsystem host the scheduled tasks use, so
        # recovery never draws a window. This is the one code path measured to
        # produce zero visible windows regardless of whether the caller itself
        # has a console; keeping it the single mechanism means the launch
        # behaviour cannot drift between "started by the task" and "started by
        # the watchdog".
        Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\wscript.exe') `
            -ArgumentList "//B //nologo `"$HiddenHost`" `"$Launcher`" $Port" `
            -WorkingDirectory $BackendDir `
            -WindowStyle Hidden `
            -ErrorAction Stop | Out-Null
    } catch {
        $state.consecutiveFailures = [int]$state.consecutiveFailures + 1
        if ($state.consecutiveFailures -ge $FailureThreshold) {
            $state.suspended = $true
            $state.suspendedAt = $now.ToString('yyyy-MM-ddTHH:mm:sszzz')
        }
        $state.backoffMinutes = $BackoffLadder[[Math]::Min($state.consecutiveFailures - 1, $BackoffLadder.Count - 1)]
        Save-State $state
        Write-WatchdogLog "launch failed: $($_.Exception.Message)"
        Write-Lifecycle -Event 'launch_failed' -Detail $_.Exception.Message
        exit 1
    }

    # ---- wait for health --------------------------------------------------
    $deadline = (Get-Date).AddSeconds($StartWaitSeconds)
    $healthy = $false
    $lastDetail = 'no probe completed'
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
        if (-not (Test-PortListening)) { $lastDetail = 'port not listening yet'; continue }
        $probe = Test-Health
        if ($probe.ok) { $healthy = $true; $lastDetail = $probe.detail; break }
        $lastDetail = $probe.detail
    }

    if ($healthy) {
        # Keep consecutiveFailures as-is: only a later independent healthy probe
        # (top of this script, next run) is allowed to declare full recovery.
        $state.lastProbeStatus = 'healthy'
        Save-State $state
        Write-WatchdogLog "recovered: $lastDetail"
        Write-Lifecycle -Event 'restart_succeeded' -Detail $lastDetail -ProcessId (Get-ListenerPid)
        exit 0
    }

    $state.consecutiveFailures = [int]$state.consecutiveFailures + 1
    $state.backoffMinutes = $BackoffLadder[[Math]::Min($state.consecutiveFailures - 1, $BackoffLadder.Count - 1)]
    if ($state.consecutiveFailures -ge $FailureThreshold) {
        $state.suspended = $true
        $state.suspendedAt = (Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz')
        Write-WatchdogLog "suspending after $($state.consecutiveFailures) failed launches"
        Write-Lifecycle -Event 'suspended' -Detail "failures=$($state.consecutiveFailures) last=$lastDetail"
    } else {
        Write-Lifecycle -Event 'restart_failed' -Detail "backoff=$($state.backoffMinutes)m last=$lastDetail"
    }
    Save-State $state
    Write-WatchdogLog "launch did not become healthy within ${StartWaitSeconds}s: $lastDetail"
    exit 1
} finally {
    if ($lockStream) {
        try { $lockStream.Close() } catch { }
    }
}
