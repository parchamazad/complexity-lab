#!/bin/bash
# complexity-lab one-click launcher (macOS / Linux)
# Creates .venv on first run, installs dependencies, opens Jupyter Lab.
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 not found."
    echo "macOS: run  xcode-select --install   (or install from python.org)"
    exit 1
fi

if [ ! -d .venv ]; then
    echo "Creating virtual environment .venv ..."
    python3 -m venv .venv || exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if [ ! -f .venv/.installed ]; then
    echo "Installing dependencies (first run only, ~2-3 minutes) ..."
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    pip install -e . || exit 1
    touch .venv/.installed
fi

echo "Starting Jupyter Lab ... (browser opens; Ctrl-C here to stop)"
jupyter lab
