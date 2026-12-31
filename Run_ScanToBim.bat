@echo off
setlocal
cd /d "%~dp0"

REM Check if virtual environment exists
if not exist ".venv\Scripts\pythonw.exe" (
    echo [INFO] Virtual environment not found. Running automated setup...
    call setup.bat
    exit /b
)

REM Launch Scan-to-BIM Studio GUI
".venv\Scripts\python.exe" -m scan_to_bim.ui.gui
if %errorlevel% neq 0 (
    echo [ERROR] GUI exited with code %errorlevel%.
    pause
)
exit /b
