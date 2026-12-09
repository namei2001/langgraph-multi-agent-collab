@echo off
rem ============================================================================
rem  Thin wrapper so the watchdog can be registered from a double-click or a
rem  plain cmd prompt without remembering the PowerShell invocation.
rem
rem  The real logic lives in setup-watchdog.ps1 (UTF-8, Chinese messages).
rem  This file is ASCII-only on purpose - see run-backend.cmd for why.
rem ============================================================================
setlocal
set "HERE=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%setup-watchdog.ps1" %*
set "CODE=%ERRORLEVEL%"
endlocal & exit /b %CODE%
