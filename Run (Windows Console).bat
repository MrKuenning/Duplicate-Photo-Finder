@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Virtual environment not found and Python is not on PATH.
        echo Please run "Install (Windows).bat" first.
        pause
        exit /b 1
    )
    set "PY_EXE=python"
)

echo Launching Photo ^& Slide Duplicate Finder ^(Console Mode^)...
"%PY_EXE%" "%~dp0app\main.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo Application exited with error code %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%
