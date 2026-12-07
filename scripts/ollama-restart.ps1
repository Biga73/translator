# Перезапускает Ollama, чтобы сервер подхватил переменные окружения, и ждёт ответа /api/tags.
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'

Get-Process | Where-Object Name -match '^ollama' | ForEach-Object {
    Write-Host "stop: $($_.Name) pid=$($_.Id)"
    Stop-Process -Id $_.Id -Force
}
Start-Sleep -Seconds 3

# Трей-приложение, а не «ollama serve»: именно так Ollama стартует вместе с Windows,
# поэтому сервер после перезагрузки получит те же переменные.
$app = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if ($app) { $app = Join-Path (Split-Path $app) 'ollama app.exe' }
if (-not $app -or -not (Test-Path $app)) {
    $app = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama app.exe'
}
if (-not (Test-Path $app)) {
    Write-Host 'Ошибка: не найден "ollama app.exe". Запустите Ollama вручную и повторите.'
    exit 1
}
Start-Process -FilePath $app | Out-Null

$ok = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3 | Out-Null; $ok = $true; break } catch {}
}
Write-Host "health: $ok"
if (-not $ok) {
    Write-Host 'Ошибка: Ollama не ответил за 30 секунд.'
    exit 1
}
