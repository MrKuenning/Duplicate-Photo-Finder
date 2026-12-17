@echo off
setlocal
cd /d "%~dp0"

REM If CLI flags like --help, --version, or --console are passed, run with console Python
for %%A in (%*) do (
    if /i "%%~A"=="--help" goto :run_console
    if /i "%%~A"=="-h" goto :run_console
    if /i "%%~A"=="--version" goto :run_console
    if /i "%%~A"=="--console" goto :run_console
)

REM Normal GUI launch: use pythonw.exe so no console window stays open
set "PYW_EXE=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW_EXE%" (
    where pythonw >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] pythonw.exe was not found. Please run "Install (Windows).bat" first.
        pause
        exit /b 1
    )
    set "PYW_EXE=pythonw"
)

start "" "%PYW_EXE%" "%~dp0app\main.py" %*
exit /b 0

:run_console
set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
"%PY_EXE%" "%~dp0app\main.py" %*
exit /b %ERRORLEVEL%
