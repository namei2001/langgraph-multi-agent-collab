@echo off
rem ============================================================================
rem  Enable logon autostart for the LangGraph collaboration backend.
rem
rem  Thin ASCII wrapper around setup-autostart.ps1 so you can double-click it or
rem  run it from cmd.exe without fighting the execution policy.
rem
rem  Extra arguments are forwarded, e.g.:
rem      setup-autostart.cmd -Port 8010 -TaskName MyBackend -StartNow
rem ============================================================================

setlocal

rem -ExecutionPolicy Bypass is used per-invocation instead of changing the
rem machine-wide policy, which would need admin rights (Get-ExecutionPolicy
rem reports Undefined/Restricted on a default Windows install).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-autostart.ps1" %*
set "CODE=%ERRORLEVEL%"

if not "%CODE%"=="0" (
    echo.
    echo [setup] finished with exit code %CODE%
)
endlocal & exit /b %CODE%
