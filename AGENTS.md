# Translator — правила проекта

Полностью локальный переводчик книг (EPUB, EN→RU) на Ollama. Личное использование.
Windows, Python 3.11 в venv. **Без Docker, без WSL, без облачных API.**

## Железо и модели

- GPU: RTX 3090 24 GB. Модель должна целиком помещаться в VRAM.
- Ollama: `http://127.0.0.1:11434`, модели лежат в `D:\models\ollama` (переменная `OLLAMA_MODELS`).
- Основная модель по умолчанию: `translategemma:27b` (Q4_K_M, 17 GB, 131k ctx).
- Альтернативы для сравнения: `gemma4:31b`, `qwen3.8:27b`. Модель не хардкодится в коде — только в `configs/default.yaml`.

## Команды

```bat
.venv\Scripts\activate
translator check
translator models
translator translate data\input\book.epub --to ru
translator translate data\input\book.epub --to ru --limit-chapters 1 --dry-run
pytest -q
```

## Архитектура

```
src/translator/
  cli.py            — argparse-интерфейс (translate / check / models)
  config.py         — загрузка configs/default.yaml + CLI-оверрайды
  llm/client.py     — HTTP-клиент Ollama (/api/chat, /api/tags)
  llm/prompts.py    — системный промпт и формат чанка
  documents/epub.py — чтение EPUB, извлечение блочных элементов, сборка обратно
  documents/chunker.py — группировка сегментов, маркеры [[n]], парсинг ответа
  pipeline/runner.py — оркестрация: TM → чанки → LLM → fallback → QA → сборка
  tm/store.py       — SQLite-память переводов (ключ: sha256 источника + языки)
  glossary/loader.py — YAML-глоссарий, подмешивается в промпт по чанку
  quality/qa.py     — проверки пустых/непереведённых/аномальных сегментов
```

## Инварианты (не ломать)

1. **Число блочных элементов в главе не меняется.** После применения переводов
   список элементов тот же, что до перевода.
2. **TM-ключ** — sha256 нормализованного исходного текста + пара языков.
   Повторный запуск не должен делать ни одного запроса к модели.
3. **Переводим только блочные теги**: p, h1–h6, li, blockquote, td, th, dd, dt,
   figcaption. Не трогаем pre/code, ссылки-якоря и структуру файла.
4. **Формат чанка** — `[[1]] ...`, нумерация с 1 в пределах чанка. Если ответ не
   распарсился или число блоков не совпало — fallback на перевод по одному
   сегменту, в отчёт пишется `fallbacks`.
5. **Inline-разметка внутри абзаца в MVP не сохраняется** — известное ограничение,
   следующий шаг.
6. **Ничего не писать в `D:\Book-translator` и `D:\Book-translator2`** — это старые
   проекты, не трогать.

## Проверка изменений

- `pytest -q` должен проходить без Ollama (тесты не ходят в сеть).
- E2E: `translator translate <fixture.epub> --limit-chapters 1` на маленьком файле,
  сравнить число блоков и непустоту переводов в QA-отчёте.
- После изменений в чанкере или парсере — отдельно проверить `[[n]]`-roundtrip.

## Стиль

- Только stdlib + ebooklib, beautifulsoup4, lxml, PyYAML, pytest. Новые зависимости — с обоснованием.
- Ошибки сети/модели — понятным сообщением на русском, без стектрейса по умолчанию.
- Один модуль — одна ответственность; тесты на каждое правило из инвариантов.
