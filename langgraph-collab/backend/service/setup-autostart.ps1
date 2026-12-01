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
    [switch]$StartNow,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

if ($Port -lt 1 -or $Port -gt 65535) { throw "Port 必须在 1-65535 之间，收到 $Port" }
if ($DelaySeconds -lt 0) { throw "DelaySeconds 不能为负，收到 $DelaySeconds" }

# ---- paths, derived from this script's location ------------------------------
$ServiceDir = $PSScriptRoot
if (-not $ServiceDir) { $ServiceDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
$BackendDir = Split-Path -Parent $ServiceDir
$Launcher   = Join-Path $ServiceDir 'run-backend.cmd'
$Python     = Join-Path $BackendDir '.venv\Scripts\python.exe'
$EnvFile    = Join-Path $BackendDir '.env'

Write-Host "[1/6] 后端目录：$BackendDir"

if (-not (Test-Path -LiteralPath $Launcher)) { throw "找不到启动器：$Launcher" }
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

# ---- action: cmd.exe /c run-backend.cmd <port> ------------------------------
Write-Host "[4/6] 动作：cmd.exe /c run-backend.cmd $Port"
$action = New-ScheduledTaskAction `
    -Execute "$env:SystemRoot\System32\cmd.exe" `
    -Argument "/c `"$Launcher`" $Port" `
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
    -Trigger $trigger `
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
Write-Host "  触发    ：用户登录后 $DelaySeconds 秒（$env:USERDOMAIN\$env:USERNAME）"
Write-Host "  命令    ：cmd.exe /c `"$Launcher`" $Port"
Write-Host "  工作目录：$BackendDir"
Write-Host "  监听    ：http://127.0.0.1:$Port"
Write-Host "  日志    ：$(Join-Path $BackendDir 'logs\backend.out.log')"
Write-Host "            $(Join-Path $BackendDir 'logs\backend.err.log')"
Write-Host "            $(Join-Path $BackendDir 'logs\launcher.log')"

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
