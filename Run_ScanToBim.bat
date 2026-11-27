@echo off
setlocal
cd /d "%~dp0"

REM Check if virtual environment exists
if not exist ".venv\Scripts\pythonw.exe" (
    echo [INFO] Virtual environment not found. Running automated setup...
    call setup.bat
    exit /b
)

REM Launch Scan-to-BIM Studio GUI without console window
start "" ".venv\Scripts\pythonw.exe" -m scan_to_bim.ui.gui
exit /b
