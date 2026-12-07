# Возвращает Ollama к настройкам по умолчанию: один слот, KV в fp16, без квантования.
# Удаляет только те переменные, которые ставит ollama-parallel.ps1.
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'
foreach ($name in @(
    'OLLAMA_NUM_PARALLEL', 'OLLAMA_FLASH_ATTENTION', 'OLLAMA_KV_CACHE_TYPE', 'OLLAMA_KEEP_ALIVE'
)) {
    [Environment]::SetEnvironmentVariable($name, $null, 'User')
    Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
}
Write-Host 'Переменные OLLAMA_NUM_PARALLEL / OLLAMA_FLASH_ATTENTION / OLLAMA_KV_CACHE_TYPE удалены (User)'
& (Join-Path $PSScriptRoot 'ollama-restart.ps1')
