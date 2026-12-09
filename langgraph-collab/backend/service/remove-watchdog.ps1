<#
.SYNOPSIS
    Unregister the watchdog task.

.DESCRIPTION
    Removes the watchdog task created by setup-watchdog.ps1. It does NOT touch
    the backend: a watchdog is a safety net, and pulling the net away should not
    also cut the service down. Use remove-autostart.ps1 -StopProcess for that.

.PARAMETER TaskName
    Name of the watchdog task. Default LangGraphCollabWatchdog.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-watchdog.ps1

.NOTES
    This file must keep its UTF-8 BOM.
#>
[CmdletBinding()]
param(
    [string]$TaskName = 'LangGraphCollabWatchdog'
)

$ErrorActionPreference = 'Stop'

$ServiceDir = $PSScriptRoot
if (-not $ServiceDir) { $ServiceDir = Split-Path -Parent $MyInvocation.MyCommand.Path }

$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($task) {
    if ($task.State -eq 'Running') {
        Write-Host "看门狗正在运行，先停止…"
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "已删除计划任务：$TaskName" -ForegroundColor Green
} else {
    Write-Host "没有名为 '$TaskName' 的计划任务，跳过" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "（后端未受影响。要同时停止服务： powershell -NoProfile -ExecutionPolicy Bypass -File `"$ServiceDir\remove-autostart.ps1`" -StopProcess）" -ForegroundColor Cyan
Write-Host "重新启用： powershell -NoProfile -ExecutionPolicy Bypass -File `"$ServiceDir\setup-watchdog.ps1`"" -ForegroundColor Cyan
