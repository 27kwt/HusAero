@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe goto setup
.venv\Scripts\python.exe -c "import ultralytics, cv2, torch, lap" >nul 2>&1
if not errorlevel 1 goto run
:setup
call setup_cpu.cmd
if errorlevel 1 goto fail
:run
if "%~1"=="" (
 .venv\Scripts\python.exe demo.py
) else (
 .venv\Scripts\python.exe demo.py --source "%~f1"
)
if errorlevel 1 goto fail
start "" "%~dp0runs"
exit /b 0
:fail
echo Setup or demo failed. Check the message above and Python 3.11.
pause
exit /b 1
