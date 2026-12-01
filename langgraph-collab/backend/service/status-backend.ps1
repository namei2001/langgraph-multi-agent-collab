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
    Write-Host "下次运行：登录时（延迟 30 秒后）"
}

# ---- 2. port listener -------------------------------------------------------
Write-Section "端口 $Port"
$conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($conns) {
    foreach ($c in $conns) {
        $proc = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
        $pname = if ($proc) { $proc.ProcessName } else { 'unknown' }
        Write-Host "监听中：PID=$($c.OwningProcess) 进程=$pname 地址=$($c.LocalAddress):$Port" -ForegroundColor Green
    }
} else {
    Write-Host "没有进程监听 $Port" -ForegroundColor Yellow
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
foreach ($name in @('launcher.log', 'backend.err.log', 'backend.out.log')) {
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
