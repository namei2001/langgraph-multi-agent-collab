<#
.SYNOPSIS
    Register a Windows Task Scheduler task that starts the backend when you log in.

.DESCRIPTION
    Creates (or overwrites) a task that runs service\run-backend.cmd at logon,
    so the FastAPI service listens on 127.0.0.1:<Port> without keeping a terminal
    window open.

    Nothing here is machine specific: the backend directory is derived from this
    script's own location, so the same file works for any clone and any folder
    name. The task runs as the CURRENT user with RunLevel Limited, which is what
    a non-elevated account is allowed to register - no admin prompt needed.

.PARAMETER Port
    Port the backend listens on. Default 8000. Changing it also requires
    updating the DSH plugin endpoint (dslg-plugin/cordis.patch.yml).

.PARAMETER TaskName
    Name of the scheduled task. Default LangGraphCollabBackend.

.PARAMETER DelaySeconds
    Wait this long after logon before starting. Default 30. Avoids competing
    with everything else that fires during sign-in (disk, antivirus, network).

.PARAMETER NoResumeTrigger
    Skip the extra "on system resume" trigger. By default the task also fires
    when Windows reports it has resumed from sleep/hibernate, because a logon
    trigger alone never fires again when the machine merely wakes from sleep -
    which is exactly when this backend was found dead (see README: it was killed
    by console teardown, then nobody restarted it until the next logon).

.PARAMETER ResumeDelaySeconds
    Wait this long after a resume event before starting. Default 60. Network and
    disk are the last things to settle after a resume, and the backend needs both.

.PARAMETER NoUnlockTrigger
    Skip the extra "on workstation unlock" trigger. By default the task also
    fires when the session is unlocked, giving a second cheap recovery point
    without any polling.

.PARAMETER StartNow
    Start the task immediately after registering, instead of waiting for the
    next logon.

.PARAMETER Force
    Suppress the "task already exists, overwriting" notice.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1 -Port 8010 -TaskName MyBackend -StartNow

.NOTES
    This file must keep its UTF-8 BOM. Windows PowerShell 5.1 reads BOM-less
    files as ANSI and then fails to parse the Chinese strings below.
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$TaskName = 'LangGraphCollabBackend',
    [int]$DelaySeconds = 30,
    [int]$ResumeDelaySeconds = 60,
    [switch]$NoResumeTrigger,
    [switch]$NoUnlockTrigger,
    [int]$BootDelaySeconds = 60,
    [switch]$IncludeBootTrigger,
    [switch]$StartNow,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

if ($Port -lt 1 -or $Port -gt 65535) { throw "Port 必须在 1-65535 之间，收到 $Port" }
if ($DelaySeconds -lt 0) { throw "DelaySeconds 不能为负，收到 $DelaySeconds" }
if ($ResumeDelaySeconds -lt 0) { throw "ResumeDelaySeconds 不能为负，收到 $ResumeDelaySeconds" }
if ($BootDelaySeconds -lt 0) { throw "BootDelaySeconds 不能为负，收到 $BootDelaySeconds" }

# ---- paths, derived from this script's location ------------------------------
$ServiceDir = $PSScriptRoot
if (-not $ServiceDir) { $ServiceDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
$BackendDir = Split-Path -Parent $ServiceDir
$Launcher   = Join-Path $ServiceDir 'run-backend.cmd'
$HiddenHost = Join-Path $ServiceDir 'run-hidden.vbs'
$Python     = Join-Path $BackendDir '.venv\Scripts\python.exe'
$EnvFile    = Join-Path $BackendDir '.env'

Write-Host "[1/6] 后端目录：$BackendDir"

if (-not (Test-Path -LiteralPath $Launcher)) { throw "找不到启动器：$Launcher" }
if (-not (Test-Path -LiteralPath $HiddenHost)) { throw "找不到无窗口宿主：$HiddenHost" }
if (-not (Test-Path -LiteralPath $Python))   { throw "找不到 Python：$Python（先建虚拟环境并装好依赖）" }
if (-not (Test-Path -LiteralPath $EnvFile)) {
    Write-Warning ".env 不存在：任务能起来，但没有 API 密钥，/health 会报 models_ready=false"
}

# ---- replace any existing definition ----------------------------------------
Write-Host "[2/6] 检查同名任务"
$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existing) {
    if (-not $Force) { Write-Host "      任务 '$TaskName' 已存在，将覆盖为当前配置" }
    if ($existing.State -eq 'Running') { Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "      已移除旧定义"
} else {
    Write-Host "      当前没有同名任务"
}

# ---- trigger: at logon, delayed ---------------------------------------------
Write-Host "[3/6] 触发器：用户登录后 $DelaySeconds 秒"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
# New-ScheduledTaskTrigger has no -Delay switch for logon triggers; set it after.
$trigger.Delay = "PT${DelaySeconds}S"

$triggers = @($trigger)

# A logon trigger fires once per interactive sign-in. Everything that happens
# AFTER that - resume from sleep, a manual kill, a crash - leaves the port empty
# until the next logon, which on this machine can be days apart. These extra
# triggers are the cheap, polling-free half of the recovery story (the watchdog
# scheduled task is the other half).
#
# Both are registered on the SAME task, so MultipleInstances=IgnoreNew already
# prevents two copies running concurrently, and run-backend.cmd's own port guard
# makes a superfluous start a no-op.
if (-not $NoResumeTrigger) {
    Write-Host "      追加：系统唤醒后 $ResumeDelaySeconds 秒"

    # Why an EVENT trigger instead of the obvious -AtStartup:
    # registering a boot trigger as a non-administrator fails with
    # "Access is denied" (HRESULT 0x80070005) - measured on this machine, and it
    # is the boot trigger specifically: logon, unlock and event triggers all
    # register fine under the same Limited principal. So the default recovery
    # trigger here is a power event subscription instead, which needs no rights.
    #
    # Microsoft-Windows-Power-Troubleshooter event 1 is the record Windows writes
    # when it reports the machine has resumed from a low-power state; it is the
    # same event this machine's own incident log was reconstructed from
    # (2026-12-04 09:01:58). Subscribing to it is the closest thing the Task
    # Scheduler schema offers to "on wake", since there is no dedicated trigger.
    $resumeClass = Get-CimClass -ClassName MSFT_TaskEventTrigger `
        -Namespace Root/Microsoft/Windows/TaskScheduler
    $resume = New-CimInstance -CimClass $resumeClass -ClientOnly -Property @{
        Enabled = $true
        Subscription = @"
<QueryList><Query Id="0" Path="System"><Select Path="System">*[System[Provider[@Name='Microsoft-Windows-Power-Troubleshooter'] and (EventID=1)]]</Select></Query></QueryList>
"@
    }
    # No settle delay is applied here. What keeps a resume-time start harmless is
    # the launcher's own port guard: a start that finds port <Port> already
    # listening logs a skip and exits 0, so firing early costs nothing.
    $triggers += $resume
}

if ($IncludeBootTrigger) {
    # Opt-in, and it needs an elevated shell: AtStartup is rejected with
    # Access is denied for a non-admin registration. Kept because a real cold
    # boot still benefits from it; the default path deliberately does not
    # depend on it.
    Write-Host "      追加：系统启动后 $BootDelaySeconds 秒（需要管理员注册）"
    $boot = New-ScheduledTaskTrigger -AtStartup
    $boot.Delay = "PT${BootDelaySeconds}S"
    $triggers += $boot
}

if (-not $NoUnlockTrigger) {
    Write-Host "      追加：工作站解锁时"
    # There is no "on wake from sleep" trigger in the Task Scheduler schema. The
    # closest honest signal is workstation unlock: waking a sleeping machine and
    # using it goes through this event, which is precisely the moment the log
    # shows the backend was found dead (resume 09:01:58, then unlock).
    #
    # StateChange 8 = SessionUnlock (verified by exporting a probe task and
    # reading back <StateChange>SessionUnlock</StateChange>). New-ScheduledTaskTrigger
    # cannot build this type, so it is constructed from the CIM class directly.
    $sscClass = Get-CimClass -ClassName MSFT_TaskSessionStateChangeTrigger `
        -Namespace Root/Microsoft/Windows/TaskScheduler
    $unlock = New-CimInstance -CimClass $sscClass -ClientOnly -Property @{
        Enabled     = $true
        StateChange = [uint32]8
        UserId      = "$env:USERDOMAIN\$env:USERNAME"
    }
    $triggers += $unlock
}

# ---- action: run-hidden.vbs -> run-backend.cmd <port> -----------------------
#
# Why not "cmd.exe /c run-backend.cmd": Task Scheduler starts an action with no
# console of its own, so cmd.exe (a CUI program) is given a NEW console window -
# the black box that flashes on every start, and the window this machine's
# original 0xC000013A deaths were reaped with.
#
# Why not "powershell.exe -WindowStyle Hidden ...": measured on this machine, that
# action still produced 3 visible windows whose title was powershell.exe itself.
# -WindowStyle Hidden hides the powershell HOST window; it does not stop Windows
# from allocating a fresh console for a CUI process whose parent has none.
#
# wscript.exe is a GUI-subsystem host, so the child it starts inherits no console
# at all: measured 0 windows for the same payload, and run-hidden.vbs passes the
# child's exit code back unchanged so a failed launch still marks the task failed.
Write-Host "[4/6] 动作：wscript.exe //B //nologo run-hidden.vbs run-backend.cmd $Port（无窗口）"
$action = New-ScheduledTaskAction `
    -Execute "$env:SystemRoot\System32\wscript.exe" `
    -Argument "//B //nologo `"$HiddenHost`" `"$Launcher`" $Port" `
    -WorkingDirectory $BackendDir

# ---- settings ---------------------------------------------------------------
Write-Host "[5/6] 设置与运行身份"
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -DontStopOnIdleEnd `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero)
# ExecutionTimeLimit=PT0S means "no limit"; the default (3 days) kills the
# service out from under you. DontStopOnIdleEnd overrides the default
# StopOnIdleEnd=true, which can stop the task when the machine goes idle.

$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited
# RunLevel Limited: works for accounts that are NOT administrators. Highest
# would require elevation at registration time and is unnecessary here.

$task = New-ScheduledTask `
    -Action $action `
    -Trigger $triggers `
    -Settings $settings `
    -Principal $principal `
    -Description "LangGraph collaboration backend (FastAPI + uvicorn) on http://127.0.0.1:$Port"

Write-Host "[6/6] 注册任务"
Register-ScheduledTask -TaskName $TaskName -InputObject $task | Out-Null

$info = Get-ScheduledTask -TaskName $TaskName
Write-Host ""
Write-Host "注册完成：" -ForegroundColor Green
Write-Host "  任务名称：$TaskName"
Write-Host "  状态    ：$($info.State)"
$triggerText = "用户登录后 $DelaySeconds 秒（$env:USERDOMAIN\$env:USERNAME）"
if (-not $NoResumeTrigger) { $triggerText += "；系统唤醒后（Power-Troubleshooter 事件 1）" }
if (-not $NoUnlockTrigger) { $triggerText += "；解锁时" }
if ($IncludeBootTrigger)   { $triggerText += "；系统启动后 $BootDelaySeconds 秒" }
Write-Host "  触发    ：$triggerText"
Write-Host "  命令    ：wscript.exe //B //nologo `"$HiddenHost`" `"$Launcher`" $Port（无窗口）"
Write-Host "  工作目录：$BackendDir"
Write-Host "  监听    ：http://127.0.0.1:$Port"
Write-Host "  日志    ：$(Join-Path $BackendDir 'logs\backend.out.log')"
Write-Host "            $(Join-Path $BackendDir 'logs\backend.err.log')"
Write-Host "            $(Join-Path $BackendDir 'logs\launcher.log')"
Write-Host "            $(Join-Path $BackendDir 'logs\lifecycle.jsonl')
            $(Join-Path $BackendDir 'logs\watchdog.log')"
Write-Host "  兜底    ：另需注册看门狗任务（setup-watchdog.ps1），它每 5 分钟自检一次"

if ($StartNow) {
    Write-Host ""
    Write-Host "立即启动任务…" -ForegroundColor Cyan
    Start-ScheduledTask -TaskName $TaskName
    $deadline = (Get-Date).AddSeconds(60)
    $healthy = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 1
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
            $healthy = $true
            break
        } catch { }
    }
    if ($healthy) {
        Write-Host ("  /health OK：status={0} models_ready={1}" -f $h.status, $h.models_ready) -ForegroundColor Green
    } else {
        Write-Warning "  60 秒内 /health 未就绪，请看 logs\launcher.log 与 logs\backend.err.log"
    }
}

Write-Host ""
Write-Host "查看状态： powershell -NoProfile -ExecutionPolicy Bypass -File `"$ServiceDir\status-backend.ps1`"" -ForegroundColor Cyan
Write-Host "卸载    ： powershell -NoProfile -ExecutionPolicy Bypass -File `"$ServiceDir\remove-autostart.ps1`"" -ForegroundColor Cyan
