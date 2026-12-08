@echo off
rem Поднять llama-server по профилю из configs\default.yaml и показать его вывод в этом окне.
rem Команду собирает сам проект (translator.config.server_spec) — пути к GGUF здесь нет.
rem Перевод сервер поднимает самостоятельно: это только ручная отладка старта и VRAM.
rem usage: llama-server.cmd [profile]   :: translategemma-27b | gemma4-31b | translategemma-4b
rem        llama-server.cmd print [profile] :: только напечатать команду, не запуская
chcp 65001 >nul
cd /d "%~dp0.."
".venv\Scripts\python.exe" "scripts\llama_server.py" %*
if errorlevel 1 pause
