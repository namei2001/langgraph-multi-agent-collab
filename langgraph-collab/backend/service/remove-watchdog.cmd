@echo off
rem ============================================================================
rem  Thin wrapper for remove-watchdog.ps1. ASCII-only on purpose.
rem ============================================================================
setlocal
set "HERE=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%remove-watchdog.ps1" %*
set "CODE=%ERRORLEVEL%"
endlocal & exit /b %CODE%
