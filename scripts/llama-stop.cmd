@echo off
rem Снять llama-server, оставшийся от ручного запуска или упавшего процесса студии.
rem Имя бинарника берётся из llama_bin в configs\default.yaml, порт освобождается под свой процесс.
rem Обычному переводу скрипт не нужен: сервер поднимает и останавливает сам пайплайн.
chcp 65001 >nul
cd /d "%~dp0.."
".venv\Scripts\python.exe" "scripts\llama_server.py" stop
if errorlevel 1 pause
