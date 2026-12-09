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
rem
rem  NO CONSOLE HOST: the backend is started with pythonw.exe (a WINDOWS_GUI
rem  image), not python.exe (WINDOWS_CUI). A CUI child attaches to this cmd's
rem  console, so when the interactive session ends - logoff, session switch,
rem  console teardown - Windows sends CTRL_CLOSE_EVENT to the whole console
rem  process list and the backend dies with 0xC000013A (STATUS_CONTROL_C_EXIT).
rem  That is exactly the exit code this task recorded on 2026-12-04 09:02:29.
rem  A GUI-subsystem process does not join the parent console, so it cannot be
rem  killed that way.
rem
rem  TRADE-OFF: without a console there is no Ctrl+C, so there is no graceful
rem  shutdown path any more. Stop it with remove-autostart.ps1 -StopProcess (or
rem  Stop-Process on the listening pid); the records ledger appends+flushes per
rem  row and SQLite runs with a WAL, so a hard stop does not corrupt state.
rem
rem  LOGGING: unchanged. Redirection is performed by cmd, so it still applies
rem  to a GUI-subsystem child; PYTHONUNBUFFERED=1 keeps the file current
rem  instead of sitting in a block buffer until exit.
rem ============================================================================

setlocal EnableExtensions

rem Keep pytest / uvicorn output readable in the log files regardless of the
rem machine's default code page.
chcp 65001 >nul 2>&1
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
rem A redirected GUI-subsystem process still buffers stdout; without this the
rem log file stays empty until the next flush or until the process exits.
set "PYTHONUNBUFFERED=1"

rem --- resolve backend dir from this script's location ------------------------
rem %~dp0 is ...\backend\service\ ; its parent is backend.
set "BACKEND=%~dp0.."
pushd "%BACKEND%" 2>nul
if errorlevel 1 goto no_backend

if not exist "logs" mkdir "logs" >nul 2>&1
set "OUT_LOG=logs\backend.out.log"
set "ERR_LOG=logs\backend.err.log"
set "LAUNCH_LOG=logs\launcher.log"
set "LIFECYCLE_LOG=logs\lifecycle.jsonl"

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
call :rotate "%LIFECYCLE_LOG%"

rem --- single instance guard --------------------------------------------------
rem If the port is already listening, an instance is up: exit 0 (not a failure)
rem so Task Scheduler does not show a red "last run failed". The scheduler's
rem own MultipleInstances=IgnoreNew only covers re-triggers while the task
rem instance is still Running; this covers a manually started backend too.
powershell -NoProfile -ExecutionPolicy Bypass -Command "if (Get-NetTCPConnection -LocalPort %PORT_NUM% -State Listen -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }" >nul 2>&1
if errorlevel 1 goto already_running

if not exist ".env" call :log "WARN: .env not found - no API keys, /health will report models_unavailable"
if not exist ".venv\Scripts\python.exe" goto no_python

rem Prefer pythonw.exe: same interpreter, WINDOWS_GUI subsystem, so the backend
rem does not inherit this cmd's console and survives console teardown.
rem Fall back to python.exe when the venv has no pythonw (older venvs, or a
rem venv built on a layout that lacks it) - the backend then keeps the old
rem console-bound behaviour, which is degraded but still functional.
set "PY_EXE=.venv\Scripts\pythonw.exe"
if not exist "%PY_EXE%" set "PY_EXE=.venv\Scripts\python.exe"
if /i "%PY_EXE%"==".venv\Scripts\python.exe" call :log "WARN: pythonw.exe not found, falling back to python.exe (console-bound: console teardown still kills it)"

rem Hand the pid file to start.py so status/stop can identify this process
rem without guessing from the listening socket's owner.
set "BACKEND_PID_FILE=%CD%\logs\backend.pid"

rem Same idea for the lifecycle log: start.py appends boot/crash/shutdown rows to
rem the file this launcher already created, so all three writers share one path.
set "BACKEND_LIFECYCLE_LOG=%CD%\logs\lifecycle.jsonl"

call :log "starting backend on port %PORT_NUM% via %PY_EXE%"
call :lifecycle launch "exe=%PY_EXE%"
"%PY_EXE%" start.py %PORT_NUM% 1>>"%OUT_LOG%" 2>>"%ERR_LOG%"
set "CODE=%ERRORLEVEL%"
call :log "backend exited, code=%CODE%"
call :lifecycle exit "backend process returned" %CODE%
popd
exit /b %CODE%

:already_running
call :log "port %PORT_NUM% already listening, skip launch"
call :lifecycle skip "port already listening"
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

:lifecycle
rem B1: machine-readable lifecycle log, one JSON object per line. Written by all
rem three participants (this launcher, start.py, watchdog-backend.ps1) so a
rem "why did it stop / who started it" question can be answered by one file
rem instead of correlating three text logs across different code pages.
rem
rem The timestamp comes from PowerShell rather than %DATE%/%TIME% because those
rem are locale formatted (this machine prints 2026/12/04 and 10:32:47,86) and a
rem consumer would have to guess the layout per machine. 'o'-style round-trip
rem output is unambiguous.
rem
rem A JSON line that fails to parse is worse than no line, so every field is a
rem fixed token: no free text except the detail argument, which callers keep
rem free of quotes and backslashes.
set "LIFE_EVENT=%~1"
set "LIFE_DETAIL=%~2"
set "LIFE_CODE=%~3"
if not defined LIFE_CODE set "LIFE_CODE=null"
set "LIFE_TS="
for /f "usebackq delims=" %%T in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "(Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz')"`) do set "LIFE_TS=%%T"
if not defined LIFE_TS set "LIFE_TS=unknown"
>>"%LIFECYCLE_LOG%" echo {"ts":"%LIFE_TS%","source":"launcher","event":"%LIFE_EVENT%","pid":null,"port":%PORT_NUM%,"code":%LIFE_CODE%,"detail":"%LIFE_DETAIL%"}
exit /b 0

:rotate
if not exist "%~1" exit /b 0
for %%F in ("%~1") do if %%~zF GTR 10485760 move /y "%~1" "%~1.1" >nul 2>&1
exit /b 0
