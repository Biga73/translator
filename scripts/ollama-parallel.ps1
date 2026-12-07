# Включает параллельные слоты в Ollama — нужно для parallel > 1 в configs\default.yaml.
# Переменные пишутся в окружение пользователя, их подхватит трей-приложение после рестарта.
# KV квантуется (q8_0) только вместе с flash attention: без неё Ollama переменную игнорирует.
param([int]$Parallel = 3)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'
$vars = [ordered]@{
    OLLAMA_NUM_PARALLEL = "$Parallel"
    OLLAMA_FLASH_ATTENTION = 'true'
    OLLAMA_KV_CACHE_TYPE = 'q8_0'
}
foreach ($name in @($vars.Keys)) {
    [Environment]::SetEnvironmentVariable($name, $vars[$name], 'User')
    # Start-Process даёт детям окружение этого процесса, а не реестра: без этой строки
    # перезапущенный трей стартует со старыми значениями.
    Set-Item -Path "Env:$name" -Value $vars[$name]
}
Write-Host "OLLAMA_NUM_PARALLEL=$Parallel, OLLAMA_FLASH_ATTENTION=true, OLLAMA_KV_CACHE_TYPE=q8_0 (User)"

if ($Parallel -gt 1) {
    Write-Host 'Проверьте num_ctx: несколько слотов должны целиком помещаться в 24 ГБ VRAM.'
}

& (Join-Path $PSScriptRoot 'ollama-restart.ps1')
