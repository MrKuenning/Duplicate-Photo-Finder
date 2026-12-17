#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -x ".venv/bin/python" ]]; then
    PYTHON_EXE=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    echo "[NOTE] Virtual environment .venv not found; using system python3."
    PYTHON_EXE="python3"
elif command -v python >/dev/null 2>&1; then
    echo "[NOTE] Virtual environment .venv not found; using system python."
    PYTHON_EXE="python"
else
    echo "[ERROR] Python not found. Please run ./install.sh first."
    exit 1
fi

exec "$PYTHON_EXE" app/main.py "$@"
