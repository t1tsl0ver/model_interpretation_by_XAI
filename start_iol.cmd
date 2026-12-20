@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 -m xai_app.desktop
if errorlevel 1 pause
