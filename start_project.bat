@echo off
title KrishiMitra - Starting Servers
color 0A

echo ============================================
echo   KrishiMitra - AI Agriculture Platform
echo   Starting Development Servers
echo ============================================
echo.

:: ── Start Backend ───────────────────────────────────────────
echo Starting Flask backend on port 5000...
start "KrishiMitra Backend" cmd /k "cd /d "%~dp0backend" && call venv\Scripts\activate.bat && echo Backend starting... && python app.py"

:: Wait a moment for backend to boot
timeout /t 3 /nobreak >nul

:: ── Start Frontend ──────────────────────────────────────────
echo Starting React frontend on port 5173...
start "KrishiMitra Frontend" cmd /k "cd /d "%~dp0frontend" && echo Frontend starting... && npm run dev"

:: Wait for frontend to boot
timeout /t 5 /nobreak >nul

:: ── Open Browser ────────────────────────────────────────────
echo.
echo Opening browser...
start "" "http://localhost:5173"

echo.
echo ============================================
echo   Both servers are running!
echo.
echo   Frontend : http://localhost:5173
echo   Backend  : http://localhost:5000
echo   API Test : http://localhost:5000/health
echo.
echo   Close the two server windows to stop.
echo ============================================
