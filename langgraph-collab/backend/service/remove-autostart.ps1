<#
.SYNOPSIS
    Remove the logon autostart task (optionally stopping the running backend).

.DESCRIPTION
    Unregisters the scheduled task created by setup-autostart.ps1. With
    -StopProcess it also stops whatever process is listening on -Port, so the
    service really goes away instead of lingering as an orphan.

.PARAMETER TaskName
    Name of the scheduled task. Default LangGraphCollabBackend.
    Must match what you passed to setup-autostart.ps1.

.PARAMETER Port
    Port used to find the listening process when -StopProcess is given.
    Default 8000.

.PARAMETER StopProcess
    Also stop the process currently listening on -Port.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1 -StopProcess

.NOTES
    This file must keep its UTF-8 BOM (Windows PowerShell 5.1 reads BOM-less
    files as ANSI and fails on the Chinese text below).
#>
[CmdletBinding()]
param(
    [string]$TaskName = 'LangGraphCollabBackend',
    [int]$Port = 8000,
    [switch]$StopProcess
)

$ErrorActionPreference = 'Stop'

$ServiceDir = $PSScriptRoot
if (-not $ServiceDir) { $ServiceDir = Split-Path -Parent $MyInvocation.MyCommand.Path }

$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($task) {
    if ($task.State -eq 'Running') {
        Write-Host "任务正在运行，先停止…"
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "已删除计划任务：$TaskName" -ForegroundColor Green
} else {
    Write-Host "没有名为 '$TaskName' 的计划任务，跳过" -ForegroundColor Yellow
}

if ($StopProcess) {
    # Killing the listener is what actually frees the port: unregistering a task
    # only prevents FUTURE launches, it does not touch processes already started.
    $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        foreach ($c in $conns) {
            $proc = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
            $name = if ($proc) { $proc.ProcessName } else { 'unknown' }
            Write-Host "停止端口 $Port 上的进程 PID=$($c.OwningProcess) ($name)"
            Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 1
        if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
            Write-Warning "端口 $Port 仍在监听，可能被其他程序占用"
        } else {
            Write-Host "端口 $Port 已释放" -ForegroundColor Green
        }
    } else {
        Write-Host "端口 $Port 上没有监听进程" -ForegroundColor Yellow
    }
} else {
    Write-Host "（未加 -StopProcess，正在运行的后端不会被停止）"
}

Write-Host ""
Write-Host "重新启用： powershell -NoProfile -ExecutionPolicy Bypass -File `"$ServiceDir\setup-autostart.ps1`"" -ForegroundColor Cyan
