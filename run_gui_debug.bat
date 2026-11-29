@echo off
title GateSentinel - Debug Mode
cd /d "%~dp0"
echo ======================================================
echo    GateSentinel ALPR - DEBUG MODE (shows all logs)
echo ======================================================
echo.
.venv\Scripts\python.exe scripts\demo_live.py --source 0
pause
