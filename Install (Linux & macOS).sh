#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  AI Face Tagger v1.1 - Installation Script (Linux / macOS)"
echo "============================================================"
echo

# Locate Python 3.10+
PYTHON_BIN=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
        PYTHON_BIN="$cand"
        break
    fi
done

if [[ -z "$PYTHON_BIN" ]]; then
    echo "[ERROR] Python 3.10+ was not found on PATH."
    echo "Install Python 3.10+ via your package manager or https://www.python.org/downloads/"
    exit 1
fi

echo "Found $($PYTHON_BIN --version)"

# Create virtual environment if needed
if [[ ! -x ".venv/bin/python" ]]; then
    echo
    echo "Creating virtual environment in .venv ..."
    "$PYTHON_BIN" -m venv .venv
else
    echo "Virtual environment .venv already exists."
fi

VENV_PY=".venv/bin/python"

echo
echo "Upgrading pip..."
"$VENV_PY" -m pip install --upgrade pip

echo
echo "Installing dependencies from requirements.txt ..."
"$VENV_PY" -m pip install -r requirements.txt

# Optional GPU backend selection on Linux with NVIDIA GPU
if [[ "$(uname -s)" == "Linux" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    echo
    echo "NVIDIA GPU detected! Select ONNX Runtime backend:"
    echo "  [1] NVIDIA CUDA 13 GPU (Recommended for RTX 50-series / Blackwell)"
    echo "  [2] NVIDIA CUDA 12 GPU (RTX 20/30/40-series)"
    echo "  [3] CPU only (Keep default)"
    read -r -p "Choose backend [1, 2, or 3] (default 3): " BACKEND_CHOICE

    if [[ "$BACKEND_CHOICE" == "1" ]]; then
        echo "Switching cleanly to onnxruntime-gpu + CUDA 13 / cuDNN 9 runtime wheels..."
        "$VENV_PY" -m pip uninstall -y onnxruntime onnxruntime-gpu \
            nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cublas-cu12 \
            nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12 || true
        "$VENV_PY" -m pip install --no-cache-dir --force-reinstall \
            onnxruntime-gpu "nvidia-cuda-runtime<13.5" nvidia-cublas nvidia-cufft \
            nvidia-curand "nvidia-cuda-nvrtc<13.5" "nvidia-nvjitlink<13.5" nvidia-cudnn-cu13
    elif [[ "$BACKEND_CHOICE" == "2" ]]; then
        echo "Switching cleanly to onnxruntime-gpu 1.22.0 + CUDA 12 / cuDNN 9 runtime wheels..."
        "$VENV_PY" -m pip uninstall -y onnxruntime onnxruntime-gpu \
            nvidia-cuda-runtime nvidia-cudnn-cu13 nvidia-cublas \
            nvidia-cufft nvidia-curand nvidia-cuda-nvrtc nvidia-nvjitlink || true
        "$VENV_PY" -m pip install --no-cache-dir --force-reinstall \
            "onnxruntime-gpu==1.22.0" nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 \
            nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
            nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12
    fi
fi

echo
echo "Verifying ONNX Runtime..."
if ! "$VENV_PY" -c "import onnxruntime as ort; assert hasattr(ort, 'InferenceSession'); print('ONNX Runtime OK:', ort.__version__, ort.get_available_providers())"; then
    echo "[WARNING] ONNX Runtime verification failed. Reinstalling CPU onnxruntime cleanly..."
    "$VENV_PY" -m pip uninstall -y onnxruntime onnxruntime-gpu || true
    "$VENV_PY" -m pip install --no-cache-dir --force-reinstall onnxruntime
fi

echo
if command -v exiftool >/dev/null 2>&1; then
    echo "ExifTool detected - version $(exiftool -ver)"
else
    echo "[NOTE] ExifTool was not found on PATH."
    echo "ExifTool is required to write face tags back to photo files:"
    if [[ "$(uname -s)" == "Darwin" ]]; then
        echo "  macOS:  brew install exiftool"
    else
        echo "  Ubuntu/Debian: sudo apt install libimage-exiftool-perl"
        echo "  Fedora:        sudo dnf install perl-Image-ExifTool"
        echo "  Arch:          sudo pacman -S perl-image-exiftool"
    fi
fi

chmod +x "$SCRIPT_DIR/run.sh" 2>/dev/null || true

echo
echo "============================================================"
echo "  Installation complete! Run ./run.sh to start the app."
echo "============================================================"
