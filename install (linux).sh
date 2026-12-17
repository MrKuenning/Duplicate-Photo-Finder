#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  Photo & Slide Duplicate Finder - Linux Setup / Installer"
echo "============================================================"
echo

BACKEND="auto"
for arg in "$@"; do
    case "$arg" in
        --cuda) BACKEND="cuda" ;;
        --rocm) BACKEND="rocm" ;;
        --cpu)  BACKEND="cpu" ;;
    esac
done

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 was not found on PATH."
    echo "Install Python 3.10+ and venv (e.g. sudo apt install python3 python3-venv python3-pip)."
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment in .venv ..."
    python3 -m venv .venv
else
    echo "Using existing virtual environment in .venv"
fi

VENV_PY="$SCRIPT_DIR/.venv/bin/python"
echo "Virtual env Python: $("$VENV_PY" --version)"
echo

echo "Upgrading pip..."
"$VENV_PY" -m pip install --upgrade pip
echo

if [ "$BACKEND" = "auto" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        BACKEND="cuda"
    else
        BACKEND="cpu"
    fi
fi

if [ "$BACKEND" = "cuda" ]; then
    echo "Installing PyTorch with NVIDIA CUDA 12.4 support..."
    "$VENV_PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
elif [ "$BACKEND" = "rocm" ]; then
    echo "Installing PyTorch with AMD ROCm support..."
    "$VENV_PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
else
    echo "Installing standard PyTorch (CPU)... (Tip: pass --cuda for NVIDIA or --rocm for AMD GPUs.)"
fi

echo
echo "Installing application dependencies from requirements.txt..."
"$VENV_PY" -m pip install -r requirements.txt

chmod +x "$SCRIPT_DIR/run (linux).sh" 2>/dev/null || true

echo
echo "============================================================"
echo "  Installation complete! Run ./\"run (linux).sh\" to launch."
echo "============================================================"
