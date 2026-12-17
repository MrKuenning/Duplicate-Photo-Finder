@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Photo ^& Slide Duplicate Finder - Setup / Installer
echo ============================================================
echo.

set "USE_CUDA=0"
if /i "%~1"=="--cuda" set "USE_CUDA=1"

REM Pick base Python: prefer Python 3.10 for DirectML compatibility if py launcher has it
set "BASE_PY="
if "%USE_CUDA%"=="0" (
    py -3.10 --version >nul 2>&1
    if not errorlevel 1 set "BASE_PY=py -3.10"
)
if not defined BASE_PY (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python was not found on PATH.
        echo Please install Python 3.10 ^(64-bit^) from https://www.python.org/downloads/
        echo and check "Add Python to PATH" during installation.
        pause
        exit /b 1
    )
    set "BASE_PY=python"
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv using %BASE_PY% ...
    %BASE_PY% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo Using existing virtual environment in .venv
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
for /f "delims=" %%V in ('"%VENV_PY%" --version 2^>^&1') do echo Virtual env Python: %%V

echo.
echo Upgrading pip...
"%VENV_PY%" -m pip install --upgrade pip

echo.
if "%USE_CUDA%"=="1" (
    echo Installing PyTorch with CUDA 12.4 support + dependencies...
    "%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo [ERROR] CUDA PyTorch installation failed.
        pause
        exit /b 1
    )
    "%VENV_PY%" -m pip install -r requirements.txt
    goto :check_result
)

REM DirectML path (default)
"%VENV_PY%" -c "import torch_directml" >nul 2>&1
if not errorlevel 1 (
    echo DirectML ^(torch-directml^) is already installed in .venv.
    "%VENV_PY%" -m pip install -r requirements.txt
    goto :check_result
)

"%VENV_PY%" -c "import sys, platform; ok = (sys.version_info[:2] == (3, 10) and platform.architecture()[0] == '64bit'); sys.exit(0 if ok else 1)"
if errorlevel 1 (
    echo [NOTE] DirectML ^(torch-directml^) only publishes wheels for 64-bit Python 3.10.
    echo        This .venv is using a different Python version, so DirectML cannot be installed here.
    echo        To enable DirectML: install 64-bit Python 3.10, delete .venv, and re-run "Install (Windows).bat"
    echo        ^(Or run "Install (Windows).bat" --cuda if you have an NVIDIA GPU.^)
    echo.
    echo Continuing with standard requirements.txt ^(CPU PyTorch^)...
    "%VENV_PY%" -m pip install -r requirements.txt
    goto :check_result
)

echo Installing DirectML GPU acceleration ^(lightweight, works on NVIDIA/AMD/Intel GPUs^)...
echo ^(Tip: run "Install (Windows).bat" --cuda if you prefer NVIDIA CUDA instead.^)
"%VENV_PY%" -m pip install --pre torch-directml
if errorlevel 1 (
    echo.
    echo [WARNING] DirectML install failed. Continuing with standard requirements.txt...
)
"%VENV_PY%" -m pip install -r requirements.txt

:check_result
if errorlevel 1 (
    echo.
    echo [ERROR] Dependency installation failed. See output above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Installation complete! Double-click "Run (Windows).bat" to launch.
echo ============================================================
pause
exit /b 0
