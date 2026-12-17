#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PY_EXE="$SCRIPT_DIR/.venv/bin/python"
if [ ! -x "$PY_EXE" ]; then
    if command -v python3 >/dev/null 2>&1; then
        PY_EXE="python3"
    else
        echo "[ERROR] Virtual environment not found and python3 is not on PATH."
        echo "Please run ./\"install (linux).sh\" first."
        exit 1
    fi
fi

exec "$PY_EXE" "$SCRIPT_DIR/app/main.py" "$@"
