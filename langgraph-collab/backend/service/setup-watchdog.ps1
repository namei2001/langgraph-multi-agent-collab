<#
.SYNOPSIS
    Register (or overwrite) the watchdog scheduled task.

.DESCRIPTION
    The LangGraphCollabBackend task fires at logon, boot and unlock. None of
    those covers "the process died while nobody was looking": a manual kill, an
    OOM kill, or a stack that crashed after startup leaves port 8000 empty until
    some event happens to fire again.

    This registers a second, independent task that simply runs
    service\watchdog-backend.ps1 every few minutes. The script decides whether
    anything needs doing; this registration only provides the clock.

    Two tasks instead of one, on purpose:
      - The backend task's state then still means "a launch was attempted", which
        is what the operator reads when debugging.
      - A wedged backend task cannot block its own recovery, because recovery is
        driven by a different task.
      - Either task can be removed without touching the other.

.PARAMETER Port
    Port to probe. Default 8000. Must match setup-autostart.ps1.

.PARAMETER TaskName
    Name of the watchdog task. Default LangGraphCollabWatchdog.

.PARAMETER IntervalMinutes
    How often to probe. Default 5. Below ~2 minutes the probes are pure noise for
    a service whose restart takes ~10 seconds, and the log grows without bound.

.PARAMETER FailureThreshold
    Passed through to the watchdog: consecutive failures before it suspends.

.PARAMETER RunNow
    Run one probe immediately after registering, so a dead backend is recovered
    right away instead of up to IntervalMinutes later.

.PARAMETER Force
    Suppress the "task already exists, overwriting" notice.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-watchdog.ps1 -RunNow

.NOTES
    This file must keep its UTF-8 BOM.
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$TaskName = 'LangGraphCollabWatchdog',
    [int]$IntervalMinutes = 5,
    [int]$FailureThreshold = 5,
    [switch]$RunNow,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

if ($Port -lt 1 -or $Port -gt 65535) { throw "Port 必须在 1-65535 之间，收到 $Port" }
if ($IntervalMinutes -lt 1) { throw "IntervalMinutes 至少 1 分钟，收到 $IntervalMinutes" }
if ($FailureThreshold -lt 1) { throw "FailureThreshold 至少 1，收到 $FailureThreshold" }

$ServiceDir = $PSScriptRoot
if (-not $ServiceDir) { $ServiceDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
$BackendDir = Split-Path -Parent $ServiceDir
$Watchdog   = Join-Path $ServiceDir 'watchdog-backend.ps1'
$HiddenHost = Join-Path $ServiceDir 'run-hidden.vbs'
$LogDir     = Join-Path $BackendDir 'logs'

Write-Host "[1/5] 看门狗脚本：$Watchdog"
if (-not (Test-Path -LiteralPath $Watchdog)) { throw "找不到看门狗脚本：$Watchdog" }
if (-not (Test-Path -LiteralPath $HiddenHost)) { throw "找不到无窗口宿主：$HiddenHost" }
if (-not (Test-Path -LiteralPath $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }

Write-Host "[2/5] 检查同名任务"
$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existing) {
    if (-not $Force) { Write-Host "      任务 '$TaskName' 已存在，将覆盖为当前配置" }
    if ($existing.State -eq 'Running') { Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "      已移除旧定义"
} else {
    Write-Host "      当前没有同名任务"
}

# ---- action: run-hidden.vbs -> powershell -File watchdog-backend.ps1 --------
# The action must run under a LIMITED principal with no console. Two separate
# requirements meet here:
#
#   * -NonInteractive -File keeps a stray Read-Host from sitting invisible forever
#     and leaving the task looking "Running" (that part is unchanged);
#   * the wscript host is what actually removes the window. powershell.exe is a
#     CUI program, so an action that named it directly was given a fresh console
#     by Windows - measured 3 visible windows per run, titled powershell.exe, i.e.
#     the watchdog itself flashed a black box every 5 minutes.
#     wscript.exe is GUI-subsystem, so the payload inherits no console.
Write-Host "[3/5] 动作：wscript -> powershell -File watchdog-backend.ps1 -Port $Port（无窗口）"
$action = New-ScheduledTaskAction `
    -Execute "$env:SystemRoot\System32\wscript.exe" `
    -Argument "//B //nologo `"$HiddenHost`" `"$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe`" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$Watchdog`" -Port $Port -FailureThreshold $FailureThreshold" `
    -WorkingDirectory $BackendDir

# ---- trigger: every N minutes, indefinitely ---------------------------------
# A time trigger with Repetition and NO EndBoundary repeats forever; a trigger
# with an end date would silently stop the watchdog after that date, which is
# worse than not having one (it looks installed).
Write-Host "[4/5] 触发器：每 $IntervalMinutes 分钟"
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes)
$trigger.Repetition.StopAtDurationEnd = $false

# ---- settings ---------------------------------------------------------------
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -DontStopOnIdleEnd `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -RestartCount 0 `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 2)
# ExecutionTimeLimit here is SHORT on purpose, unlike the backend's PT0S: a
# watchdog run that hangs must not sit in "Running" forever, because
# MultipleInstances=IgnoreNew would then suppress every later probe. Two minutes
# is well above the worst case (60s start wait + probes).
# RestartCount 0: the watchdog has its own retry cadence; letting the scheduler
# also retry a failed run would double the launch rate.

$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited

$task = New-ScheduledTask `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Principal $principal `
    -Description "Watchdog for the LangGraph collaboration backend on http://127.0.0.1:$Port (probes /health every $IntervalMinutes minutes)"

Write-Host "[5/5] 注册任务"
Register-ScheduledTask -TaskName $TaskName -InputObject $task | Out-Null

$info = Get-ScheduledTask -TaskName $TaskName
Write-Host ""
Write-Host "注册完成：" -ForegroundColor Green
Write-Host "  任务名称：$TaskName"
Write-Host "  状态    ：$($info.State)"
Write-Host "  触发    ：每 $IntervalMinutes 分钟"
Write-Host "  脚本    ：$Watchdog"
Write-Host "  日志    ：$(Join-Path $LogDir 'watchdog.log')"
Write-Host "            $(Join-Path $LogDir 'lifecycle.jsonl')"
Write-Host "  状态文件：$(Join-Path $LogDir 'watchdog-state.json')"

if ($RunNow) {
    Write-Host ""
    Write-Host "立即运行一次自检…" -ForegroundColor Cyan
    Start-ScheduledTask -TaskName $TaskName
    Start-Sleep -Seconds 3
    $statePath = Join-Path $LogDir 'watchdog-state.json'
    if (Test-Path -LiteralPath $statePath) {
        Write-Host "  状态：$((Get-Content -LiteralPath $statePath -Raw -Encoding UTF8).Trim())"
    } else {
        Write-Host "  尚无状态文件（首轮可能仍在探测）" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "查看状态： powershell -NoProfile -ExecutionPolicy Bypass -File `"$ServiceDir\status-backend.ps1`""
Write-Host "卸载    ： powershell -NoProfile -ExecutionPolicy Bypass -File `"$ServiceDir\remove-watchdog.ps1`"" -ForegroundColor Cyan
