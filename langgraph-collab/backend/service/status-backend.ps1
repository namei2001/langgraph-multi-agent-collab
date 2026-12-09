<#
.SYNOPSIS
    Show whether the backend is running: task state, port listener, /health, recent logs.

.DESCRIPTION
    Read-only diagnostics. Nothing here changes state, so it is safe to run at
    any time, including while the service is up.

.PARAMETER TaskName
    Scheduled task name. Default LangGraphCollabBackend.

.PARAMETER Port
    Port to check. Default 8000.

.PARAMETER LogLines
    How many trailing lines to show from each log. Default 15.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File service\status-backend.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File service\status-backend.ps1 -Port 8099 -TaskName TestBackend

.NOTES
    This file must keep its UTF-8 BOM.
#>
[CmdletBinding()]
param(
    [string]$TaskName = 'LangGraphCollabBackend',
    [int]$Port = 8000,
    [int]$LogLines = 15
)

$ServiceDir = $PSScriptRoot
if (-not $ServiceDir) { $ServiceDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
$BackendDir = Split-Path -Parent $ServiceDir
$LogDir     = Join-Path $BackendDir 'logs'

function Write-Section($title) {
    Write-Host ""
    Write-Host "=== $title ===" -ForegroundColor Cyan
}

# ---- 1. scheduled task ------------------------------------------------------
Write-Section "计划任务"
$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if (-not $task) {
    Write-Host "未注册（'$TaskName' 不存在）。启用：powershell -NoProfile -ExecutionPolicy Bypass -File `"$ServiceDir\setup-autostart.ps1`"" -ForegroundColor Yellow
} else {
    $info = Get-ScheduledTaskInfo -TaskName $TaskName
    Write-Host "名称    ：$TaskName"
    Write-Host "状态    ：$($task.State)"
    Write-Host "上次运行：$($info.LastRunTime)"
    $code = $info.LastTaskResult
    # Task Scheduler reports HRESULTs; 0 is success, anything else needs decoding.
    $codeText = if ($code -eq 0) {
        '0 (成功)'
    } elseif ($code -eq 267009) {
        '267009 (正在运行)'
    } elseif ($code -eq 267011) {
        '267011 (尚未运行过)'
    } else {
        # 0xC000013A = 3221225786 = terminated by Ctrl+C / console close.
        $hex = '0x{0:X8}' -f $code
        $hint = switch ($code) {
            3221225786 { '进程被强制终止（Ctrl-C 或控制台关闭）' }
            267014     { '被用户终止' }
            2147942402 { '找不到文件（检查 run-backend.cmd 路径）' }
            2147943712 { '执行时间超限' }
            default    { '非零退出，见 logs\launcher.log 与 backend.err.log' }
        }
        "$code / $hex（$hint）"
    }
    Write-Host "上次结果：$codeText"
    # 触发器不止登录一个：唤醒与解锁时也会拉起，否则休眠唤醒后没人管。
    # 唤醒用的是电源事件订阅而不是 -AtStartup：boot 触发器在非管理员账户下
    # 注册会被拒绝（0x80070005），详见 setup-autostart.ps1 里的说明。
    $kinds = @($task.Triggers | ForEach-Object { $_.CimClass.CimClassName })
    $parts = @()
    if ($kinds -contains 'MSFT_TaskLogonTrigger')             { $parts += '登录后 30 秒' }
    if ($kinds -contains 'MSFT_TaskEventTrigger')             { $parts += '系统唤醒时' }
    if ($kinds -contains 'MSFT_TaskSessionStateChangeTrigger'){ $parts += '工作站解锁时' }
    if ($kinds -contains 'MSFT_TaskBootTrigger')              { $parts += '系统启动后 60 秒' }
    if ($parts.Count -eq 0) { $parts += '（未读到触发器）' }
    Write-Host ("触发器  ：{0}" -f ($parts -join ' / '))
}

# ---- 1b. watchdog task ------------------------------------------------------
Write-Section "看门狗任务"
$wdName = 'LangGraphCollabWatchdog'
$wd = Get-ScheduledTask -TaskName $wdName -ErrorAction SilentlyContinue
if (-not $wd) {
    Write-Host "未注册（'$wdName' 不存在）：后端挂了要等下次登录/启动/解锁才会恢复" -ForegroundColor Yellow
    Write-Host "  启用：powershell -NoProfile -ExecutionPolicy Bypass -File `"$ServiceDir\setup-watchdog.ps1`"" -ForegroundColor Yellow
} else {
    $wdInfo = Get-ScheduledTaskInfo -TaskName $wdName
    Write-Host "名称    ：$wdName"
    Write-Host "状态    ：$($wd.State)"
    Write-Host "上次运行：$($wdInfo.LastRunTime)"
    Write-Host "上次结果：$($wdInfo.LastTaskResult)"
    Write-Host "下次运行：$($wdInfo.NextRunTime)"
    $statePath = Join-Path $LogDir 'watchdog-state.json'
    if (Test-Path -LiteralPath $statePath) {
        try {
            $s = Get-Content -LiteralPath $statePath -Raw -Encoding UTF8 | ConvertFrom-Json
            $color = if ($s.suspended) { 'Red' } elseif ($s.lastProbeStatus -eq 'healthy') { 'Green' } else { 'Yellow' }
            Write-Host ("探测状态：{0}（连续失败 {1} 次，退避 {2} 分钟{3}）" -f `
                $s.lastProbeStatus, $s.consecutiveFailures, $s.backoffMinutes, `
                $(if ($s.suspended) { '，已熔断挂起' } else { '' })) -ForegroundColor $color
            if ($s.lastProbeAt) { Write-Host "  探测时间：$($s.lastProbeAt)" }
        } catch {
            Write-Host "  watchdog-state.json 解析失败：$($_.Exception.Message)" -ForegroundColor Yellow
        }
    } else {
        Write-Host "（尚无 watchdog-state.json：看门狗还没跑过一轮）" -ForegroundColor DarkGray
    }
}

# ---- 2. port listener -------------------------------------------------------
Write-Section "端口 $Port"
$listenerPid = $null
$conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($conns) {
    foreach ($c in $conns) {
        $proc = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
        $pname = if ($proc) { $proc.ProcessName } else { 'unknown' }
        $listenerPid = $c.OwningProcess
        # python.exe vs pythonw.exe is the difference between "console-bound"
        # and "survives console teardown" - worth stating explicitly.
        Write-Host "监听中：PID=$($c.OwningProcess) 进程=$pname 地址=$($c.LocalAddress):$Port" -ForegroundColor Green
        if ($pname -eq 'python') {
            Write-Host "  -> python.exe 是 CUI 进程，寄生交互式控制台；控制台回收会以 0xC000013A 连带终止它" -ForegroundColor Yellow
        }
    }
} else {
    Write-Host "没有进程监听 $Port" -ForegroundColor Yellow
}

# ---- 2b. pid file -----------------------------------------------------------
# run-backend.cmd sets BACKEND_PID_FILE before launching, so a pid recorded here
# is the process that actually runs uvicorn - not an inference from the socket.
$pidPath = Join-Path $LogDir 'backend.pid'
Write-Section "pid 文件"
if (-not (Test-Path -LiteralPath $pidPath)) {
    Write-Host "（暂无 $pidPath）" -ForegroundColor DarkGray
} else {
    $recorded = ''
    try { $recorded = (Get-Content -LiteralPath $pidPath -ErrorAction Stop | Select-Object -First 1).Trim() } catch { }
    if (-not $recorded) {
        Write-Host "文件为空：$pidPath" -ForegroundColor Yellow
    } else {
        $alive = Get-Process -Id $recorded -ErrorAction SilentlyContinue
        if ($alive) {
            Write-Host "PID=$recorded 进程=$($alive.ProcessName)（存活）"
        } else {
            Write-Host "PID=$recorded 进程不存在（上次硬停或异常退出留下的残留文件）" -ForegroundColor Yellow
        }
        if ($listenerPid -and "$listenerPid" -ne "$recorded") {
            Write-Host "  -> 与监听 PID ($listenerPid) 不一致：文件可能是残留，或端口被别的进程占用" -ForegroundColor Yellow
        }
    }
}

# ---- 3. health --------------------------------------------------------------
Write-Section "/health"
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3
    $color = if ($h.status -eq 'healthy') { 'Green' } else { 'Yellow' }
    Write-Host "status       ：$($h.status)" -ForegroundColor $color
    Write-Host "graph_ready  ：$($h.graph_ready)"
    Write-Host "database     ：$($h.database)"
    Write-Host "models_ready ：$($h.models_ready)"
    if ($h.models_unavailable -and $h.models_unavailable.Count -gt 0) {
        Write-Host "缺失模型角色 ：$($h.models_unavailable -join ', ')" -ForegroundColor Yellow
        Write-Host "  -> 检查 backend\.env 里的 API 密钥" -ForegroundColor Yellow
    }
    if ($h.sandbox) {
        Write-Host "sandbox      ：enabled=$($h.sandbox.enabled)"
    }
} catch {
    Write-Host "请求失败：$($_.Exception.Message)" -ForegroundColor Red
    Write-Host "  -> 进程可能没起来，看下面的 launcher.log / backend.err.log" -ForegroundColor Yellow
}

# ---- 4. logs ----------------------------------------------------------------
foreach ($name in @('lifecycle.jsonl', 'launcher.log', 'backend.err.log', 'watchdog.log', 'backend.out.log')) {
    $path = Join-Path $LogDir $name
    Write-Section "日志 $name"
    if (-not (Test-Path -LiteralPath $path)) {
        Write-Host "（暂无该文件）"
        continue
    }
    Write-Host $path -ForegroundColor DarkGray
    try {
        # -Encoding UTF8 matters: the launcher and uvicorn both emit UTF-8.
        Get-Content -LiteralPath $path -Tail $LogLines -Encoding UTF8 | ForEach-Object { Write-Host "  $_" }
    } catch {
        Write-Host "  读取失败：$($_.Exception.Message)" -ForegroundColor Red
    }
}

Write-Host ""
