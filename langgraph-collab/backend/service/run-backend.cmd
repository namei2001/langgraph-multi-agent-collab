@echo off
rem ============================================================================
rem  Launcher for the LangGraph collaboration backend.
rem
rem  Invoked by the Windows Task Scheduler task created by setup-autostart.ps1,
rem  but it also works standalone:
rem
rem      service\run-backend.cmd            (port defaults to 8000)
rem      service\run-backend.cmd 8099       (explicit port)
rem
rem  ENCODING: this file is intentionally ASCII-only. cmd.exe parses .cmd files
rem  with the active OEM code page, so UTF-8 Chinese here turns into mojibake
rem  and can split command lines. Keep every line ASCII.
rem
rem  SECRETS: none here. API keys live in backend\.env (gitignored) and are
rem  loaded by start.py at startup.
rem
rem  PATHS: everything is derived from %~dp0 (this script's own folder), so the
rem  checkout can live anywhere and be renamed freely.
rem ============================================================================

setlocal EnableExtensions

rem Keep pytest / uvicorn output readable in the log files regardless of the
rem machine's default code page.
chcp 65001 >nul 2>&1
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

rem --- resolve backend dir from this script's location ------------------------
rem %~dp0 is ...\backend\service\ ; its parent is backend.
set "BACKEND=%~dp0.."
pushd "%BACKEND%" 2>nul
if errorlevel 1 goto no_backend

if not exist "logs" mkdir "logs" >nul 2>&1
set "OUT_LOG=logs\backend.out.log"
set "ERR_LOG=logs\backend.err.log"
set "LAUNCH_LOG=logs\launcher.log"

rem --- port: %1, else PORT env var, else 8000 --------------------------------
set "PORT_ARG=%~1"
if not defined PORT_ARG set "PORT_ARG=%PORT%"
if not defined PORT_ARG set "PORT_ARG=8000"

set "PORT_NUM="
set /a PORT_NUM=PORT_ARG >nul 2>&1
if not defined PORT_NUM goto bad_port
if %PORT_NUM% LSS 1 goto bad_port
if %PORT_NUM% GTR 65535 goto bad_port

rem --- log rotation (keep one previous generation) ----------------------------
call :rotate "%OUT_LOG%"
call :rotate "%ERR_LOG%"
call :rotate "%LAUNCH_LOG%"

rem --- single instance guard --------------------------------------------------
rem If the port is already listening, an instance is up: exit 0 (not a failure)
rem so Task Scheduler does not show a red "last run failed". The scheduler's
rem own MultipleInstances=IgnoreNew only covers re-triggers while the task
rem instance is still Running; this covers a manually started backend too.
powershell -NoProfile -ExecutionPolicy Bypass -Command "if (Get-NetTCPConnection -LocalPort %PORT_NUM% -State Listen -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }" >nul 2>&1
if errorlevel 1 goto already_running

if not exist ".env" call :log "WARN: .env not found - no API keys, /health will report models_unavailable"
if not exist ".venv\Scripts\python.exe" goto no_python

call :log "starting backend on port %PORT_NUM%"
".venv\Scripts\python.exe" start.py %PORT_NUM% 1>>"%OUT_LOG%" 2>>"%ERR_LOG%"
set "CODE=%ERRORLEVEL%"
call :log "backend exited, code=%CODE%"
popd
exit /b %CODE%

:already_running
call :log "port %PORT_NUM% already listening, skip launch"
popd
exit /b 0

:no_backend
rem No pushd happened yet, so nothing to pop.
echo [service] cannot enter backend dir: %BACKEND%
exit /b 2

:no_python
call :log "ERROR: .venv\Scripts\python.exe not found"
popd
exit /b 3

:bad_port
echo [service] invalid port: %PORT_ARG% (expected an integer 1-65535)
exit /b 4

:log
rem Launcher messages get their own file. Under Task Scheduler there is no
rem console, so a plain echo would be lost entirely; mixing them into
rem backend.out.log would also pollute the uvicorn access log.
>>"%LAUNCH_LOG%" echo [service] %DATE% %TIME% %~1
exit /b 0

:rotate
if not exist "%~1" exit /b 0
for %%F in ("%~1") do if %%~zF GTR 10485760 move /y "%~1" "%~1.1" >nul 2>&1
exit /b 0
