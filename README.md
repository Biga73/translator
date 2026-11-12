# Translator

Локальный переводчик книг EPUB (EN→RU) на Ollama. Без интернета, без Docker.

## Установка

```bat
cd D:\translator
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## Проверка Ollama

```bat
translator check
translator models
```

`check` проверяет, что Ollama отвечает на `127.0.0.1:11434` и что модель из
`configs/default.yaml` скачана.

## Перевод

```bat
translator translate data\input\book.epub --to ru
translator translate data\input\book.epub --to ru --limit-chapters 1 --dry-run
translator translate data\input\book.epub --to ru --model gemma4:31b --out data\output\book.ru.epub
```

- Результат по умолчанию: `<имя>.ru.epub` рядом с исходником.
- Повторный запуск берёт сегменты из TM (`data\tm.sqlite3`) и не обращается к модели.
- `--limit-chapters N` — перевод первых N глав (для проверки).
- `--dry-run` — только извлечение и статистика, без LLM.
- `--glossary glossary\names.yaml` — глоссарий терминов и имён.

## Ограничения MVP

- Переводится только EPUB. DOCX и PDF — следующий этап.
- Inline-разметка внутри абзацев (`<em>`, `<strong>`, ссылки) сохраняется через
  токены `⟦n⟧…⟦/n⟧`; при их потере моделью текст остаётся, но разметка в этом
  абзаце снимается, и в отчёте появляется `inline-разметка не сохранена`.
- DRM-файлы не поддерживаются.
- Последовательная обработка чанков (один запрос за раз).

## Проверено на этой машине (RTX 3090)

- `translategemma:27b` Q4_K_M, 17 ГБ, 100% GPU, ctx 8192: **33–39 tok/s** в горячем режиме;
  первый запрос после простоя +17–20 с на загрузку модели.
- Повторный прогон того же EPUB: **0.28 с**, 0 запросов к модели (всё из TM).
- 4 абзаца ≈ 3 с генерации, 7 блоков книги-образца — 1 чанк.

