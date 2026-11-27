@echo off
setlocal EnableDelayedExpansion
title Scan-to-BIM Automated Setup & Installer
color 0b
cd /d "%~dp0"

echo ==============================================================================
echo                 Scan-to-BIM: Automated Windows Setup
echo        ASTM E57 Point Cloud to Native Autodesk Revit BIM Application
echo ==============================================================================
echo.

REM 1. Check for Python
echo [1/5] Checking Python installation...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not found in system PATH.
    echo Please install Python 3.10 to 3.13 from https://www.python.org/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)
python --version

REM 2. Create or verify virtual environment
echo.
echo [2/5] Initializing Python virtual environment (.venv)...
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo Existing virtual environment detected.
)

REM 3. Install dependencies
echo.
echo [3/5] Installing dependencies and package in editable mode...
".venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
".venv\Scripts\python.exe" -m pip install -e .
if %errorlevel% neq 0 (
    echo [ERROR] Python dependency installation failed.
    pause
    exit /b 1
)

REM 4. Build Revit Add-in assemblies
echo.
echo [4/5] Building Autodesk Revit Multi-Target Add-in (net48 and net8.0-windows)...
dotnet --version >nul 2>&1
if %errorlevel% equ 0 (
    dotnet build revit/ScanToBimRevit/ScanToBimRevit.csproj -c Release
    if %errorlevel% equ 0 (
        echo Building succeeded. Deploying Revit Add-in manifest...
        ".venv\Scripts\python.exe" src/scan_to_bim/ui/deploy_addin.py
    ) else (
        echo [WARNING] Dotnet build had warnings/errors. Revit add-in may need manual compilation.
    )
) else (
    echo [WARNING] Microsoft .NET SDK not detected. Skipping Revit Add-in compilation.
    echo If pre-compiled DLLs exist, deploying manifest...
    ".venv\Scripts\python.exe" src/scan_to_bim/ui/deploy_addin.py
)

REM 5. Create Desktop Shortcut
echo.
echo [5/5] Creating Desktop Shortcut for Scan-to-BIM Studio...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$ws = New-Object -ComObject WScript.Shell; " ^
    "$desk = [Environment]::GetFolderPath('Desktop'); " ^
    "$sc = $ws.CreateShortcut((Join-Path $desk 'Scan-to-BIM Studio.lnk')); " ^
    "$sc.TargetPath = (Join-Path '%~dp0' 'Run_ScanToBim.bat'); " ^
    "$sc.WorkingDirectory = '%~dp0'; " ^
    "$sc.Description = 'Scan-to-BIM Studio: Automated E57 Point Cloud to Native Revit BIM'; " ^
    "$sc.Save(); " ^
    "Write-Host 'Desktop shortcut created successfully ->' (Join-Path $desk 'Scan-to-BIM Studio.lnk') -ForegroundColor Green"

echo.
echo ==============================================================================
echo [SUCCESS] Scan-to-BIM Studio setup complete!
echo A shortcut 'Scan-to-BIM Studio' has been placed on your Desktop.
echo Launching application now...
echo ==============================================================================
echo.

start "" "%~dp0Run_ScanToBim.bat"
timeout /t 3 >nul
exit /b 0
