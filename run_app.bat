@echo off
:: Change directory to the folder where the batch file is located
cd /d "%~dp0"
title Face Attendance System Launcher

echo ===================================================
echo Starting Face Attendance System...
echo ===================================================

:: 1. Detect Python
set PYTHON_CMD=
python --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=python
    goto python_found
)

py --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=py
    goto python_found
)

echo [ERROR] Python is not installed or not in your system PATH.
echo Please install Python 3.10, 3.11, or 3.12 (check "Add Python to PATH" during setup).
echo Download from: https://www.python.org/downloads/
echo.
pause
exit /b

:python_found
echo [INFO] Python command detected: %PYTHON_CMD%

:: 2. Check/Create Virtual Environment
if exist ".venv" goto venv_exists

echo [INFO] Creating virtual environment (.venv)...
%PYTHON_CMD% -m venv .venv
if errorlevel 1 (
    echo [WARNING] Failed to create virtual environment. Running with system Python instead.
) else (
    echo [INFO] Virtual environment created successfully.
)

:venv_exists
if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment...
    call .venv\Scripts\activate.bat
    set PYTHON_CMD=python
) else (
    echo [WARNING] Could not activate virtual environment. Using system Python.
)

:: 3. Verify and Install Dependencies
echo [INFO] Verifying libraries...
%PYTHON_CMD% -c "import flask, cv2, numpy, sklearn, pandas" >nul 2>&1
if %errorlevel% equ 0 (
    echo [INFO] All required libraries are already installed.
    goto dependencies_ok
)

echo [INFO] Missing dependencies detected. Installing required libraries...
%PYTHON_CMD% -m pip install --upgrade pip
%PYTHON_CMD% -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install required libraries. Please check requirements.txt.
    pause
    exit /b
)

:dependencies_ok

:: 4. Start Flask Server in Background
echo [INFO] Starting Flask application server...
start "FaceAttend Server" /b %PYTHON_CMD% app.py

:: 5. Wait for Server to Bind
echo [INFO] Waiting for server to initialize...
ping 127.0.0.1 -n 5 >nul


:: 6. Launch Web App
echo [INFO] Launching Face Attendance app in your browser...
start http://127.0.0.1:5000

echo.
echo ===================================================
echo System is running successfully!
echo Close this command prompt window to stop the server.
echo ===================================================
echo.

:: Keep window open to show logs
pause
