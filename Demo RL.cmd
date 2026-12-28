@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m scripts.demo_l5 %*
if errorlevel 1 pause
