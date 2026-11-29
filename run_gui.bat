@echo off
title GateSentinel - Live GUI Demo
cd /d "%~dp0"
echo ======================================================
echo    GateSentinel ALPR - Live Camera Detection
echo ======================================================
echo.
echo TIP: Close any apps using your camera first (Teams, Zoom, browser tabs)
echo Camera: External USB (index 0)
echo Mode: TWO-STAGE - detects car/vehicle first, then reads plate inside it
echo       (Press M in the video window to toggle single-stage mode)
echo.
echo Controls in the video window:
echo   Q / Esc  = Quit
echo   M        = Toggle two-stage / single-stage
echo   S        = Save snapshot
echo   P        = Pause
echo.
.venv\Scripts\python.exe scripts\demo_live.py --source 0
pause
