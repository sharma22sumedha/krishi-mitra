@echo off
title KrishiMitra Setup
color 0A

echo ============================================
echo   KrishiMitra - AI Agriculture Platform
echo   One-Time Setup Script
echo ============================================
echo.

:: ── Backend Setup ──────────────────────────────────────────
echo [1/4] Setting up Python backend...
cd /d "%~dp0backend"

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.9+ from python.org
    pause
    exit /b 1
)

:: Create virtual environment
if not exist "venv" (
    echo Creating Python virtual environment...
    python -m venv venv
)

:: Activate and install
echo Installing Python dependencies...
call venv\Scripts\activate.bat
pip install --upgrade pip -q
pip install -r requirements.txt -q

:: Train model if no pkl files exist
if not exist "models\smart_crop_model.pkl" (
    echo.
    echo Training ML model (this takes ~30 seconds)...
    python train_model.py
) else (
    echo ML model already exists - skipping training.
)

:: ── Frontend Setup ─────────────────────────────────────────
echo.
echo [2/4] Setting up React frontend...
cd /d "%~dp0frontend"

:: Check Node.js
node --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Node.js not found. Please install Node.js 18+ from nodejs.org
    pause
    exit /b 1
)

:: Install dependencies
echo Installing Node.js dependencies (this may take a few minutes)...
npm install --legacy-peer-deps

echo.
echo ============================================
echo   Setup Complete!
echo.
echo   Now run:  start_project.bat
echo ============================================
echo.
pause
