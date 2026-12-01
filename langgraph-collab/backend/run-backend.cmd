@echo off
REM 启动 LangGraph 多模型协作后端。
REM 密钥不在本脚本里：先读同目录 .env（不入库），环境变量优先于 .env。
REM 用法：run-backend.cmd            默认 127.0.0.1:8000
REM       run-backend.cmd 8010       指定端口（需同步改插件 cordis.patch.yml）

setlocal
cd /d "%~dp0"

if "%PORT%"=="" set PORT=%~1
if "%PORT%"=="" set PORT=8000

set HOST=127.0.0.1
if "%SQLITE_PATH%"=="" set SQLITE_PATH=%~dp0checkpoints.db
set CHECKPOINTER_BACKEND=sqlite
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

if not exist ".env" (
  echo [run-backend] 未找到 .env，将只使用当前环境变量。
  echo [run-backend] 从 .env.example 复制一份并填入密钥：copy .env.example .env
)

".venv\Scripts\python.exe" start.py %PORT%

endlocal
