@echo off
rem ============================================================================
rem  Disable logon autostart for the LangGraph collaboration backend.
rem
rem  Thin ASCII wrapper around remove-autostart.ps1.
rem
rem  Extra arguments are forwarded, e.g.:
rem      remove-autostart.cmd -StopProcess
rem      remove-autostart.cmd -TaskName MyBackend -Port 8010 -StopProcess
rem ============================================================================

setlocal

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0remove-autostart.ps1" %*
set "CODE=%ERRORLEVEL%"

if not "%CODE%"=="0" (
    echo.
    echo [remove] finished with exit code %CODE%
)
endlocal & exit /b %CODE%
