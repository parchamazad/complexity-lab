@echo off
rem complexity-lab one-click launcher (Windows)
rem Creates .venv on first run, installs dependencies, opens Jupyter Lab.
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python not found. Install 3.11-3.13 from python.org
    echo and tick "Add python.exe to PATH", then run this again.
    pause
    exit /b 1
)

if not exist .venv (
    echo Creating virtual environment .venv ...
    py -3 -m venv .venv
    if errorlevel 1 ( echo venv creation failed & pause & exit /b 1 )
)

call .venv\Scripts\activate.bat

if not exist .venv\.installed (
    echo Installing dependencies ^(first run only, ~2-3 minutes^) ...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    pip install -e .
    if errorlevel 1 ( echo install failed & pause & exit /b 1 )
    type nul > .venv\.installed
)

echo Starting Jupyter Lab ... (browser opens; close this window to stop)
jupyter lab
pause
