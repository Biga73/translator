@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "ollama-parallel.ps1" %*
if errorlevel 1 pause
