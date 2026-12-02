@echo off
rem One-command demo: builds the UI if needed, starts the API on http://localhost:8000 and opens the browser.
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing "%PY%". Create the repo venv first: python -m venv .venv ^&^& .venv\Scripts\pip install -r demo\requirements-demo.txt
  exit /b 1
)
if not exist "%ROOT%demo\frontend\dist\index.html" (
  echo Building the UI ^(one time^)...
  pushd "%ROOT%demo\frontend"
  call npm install || exit /b 1
  call npm run build || exit /b 1
  popd
)
if not exist "%ROOT%demo\data\replay.json" echo NOTE: demo\data\replay.json is missing - no replay fallback. See demo\DEMO_SCRIPT.md to regenerate.
echo Starting on http://localhost:8000 - wait for "Application startup complete", the browser opens after 12 s.
start "" /b cmd /c "ping -n 13 127.0.0.1 >nul & start http://localhost:8000"
cd /d "%ROOT%"
"%PY%" -m uvicorn demo.backend.app:default_app --factory --host 127.0.0.1 --port 8000
