@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Agentic Supply Chain for Smart Cities - live system

rem ---------------------------------------------------------------------------
rem  One-click launcher for the live system (mobile app with every role, dashboard, USSD simulator, API).
rem  First run: creates a Python environment outside OneDrive and installs the packages (a few minutes).
rem  Later runs start in seconds. Close this window to stop the server.
rem ---------------------------------------------------------------------------

set "VENV=%LOCALAPPDATA%\AgenticSCM\venv"
set "VPY=%VENV%\Scripts\python.exe"

if exist "%VPY%" goto installed

set "PY="
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
  if not errorlevel 1 set "PY=py -3"
)
if not defined PY (
  where python >nul 2>nul
  if not errorlevel 1 (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY=python"
  )
)
if not defined PY (
  echo.
  echo Python 3.10 or later was not found.
  echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH", then run this file again.
  pause
  exit /b 1
)

echo Creating the Python environment in %VENV% ...
%PY% -m venv "%VENV%"
if errorlevel 1 goto fail

:installed
if exist "%VENV%\installed_v2.ok" goto run
echo Installing the packages. This happens once and takes a few minutes ...
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto fail
"%VPY%" -m pip install -e .
if errorlevel 1 goto fail
echo ok> "%VENV%\installed_v2.ok"

:run
echo.
if not exist ".env" (
  echo NOTE: no .env file with ANTHROPIC_API_KEY was found in this folder.
  echo       The system will run, but "ask your agent" and message reading will use the rules fallback.
  echo.
)
echo Starting the system on http://localhost:8000
echo   Mobile app (all roles): http://localhost:8000/app
echo   Dashboard             : http://localhost:8000/dashboard   (signs in as admin / admin)
echo   USSD                  : http://localhost:8000/ussd
echo   API docs              : http://localhost:8000/docs
echo The simulated clock runs by itself: one simulated hour every 12 seconds.
echo Close this window to stop the system.
echo.
echo The server's messages go to %TEMP%\agentic_scm_server.log, not to this window. If they came here, clicking
echo inside this window would put it in "Select" mode, and Windows would freeze the system until Esc was pressed.
echo.
start "" cmd /c "timeout /t 8 /nobreak >nul && start http://localhost:8000/dashboard && start http://localhost:8000/app"
set "AGENTIC_SCM_AUTOPLAY=1"
"%VPY%" -m uvicorn agentic_scm.app.api:app --host 127.0.0.1 --port 8000 --no-access-log > "%TEMP%\agentic_scm_server.log" 2>&1
echo.
echo The server stopped. Its last messages were:
powershell -NoProfile -Command "Get-Content -Tail 15 '%TEMP%\agentic_scm_server.log'"
echo.
echo If port 8000 was already in use, close the other program and run this file again.
pause
exit /b 0

:fail
echo.
echo Setup failed. Please send a screenshot of the messages above.
pause
exit /b 1
