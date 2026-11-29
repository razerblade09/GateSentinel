@echo off
cd /d "%~dp0"
start "" .venv\Scripts\python.exe scripts\demo_live.py --source 0
