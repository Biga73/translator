from __future__ import annotations

import asyncio
import json
import urllib.parse
from types import SimpleNamespace

import pytest

# Тонкий слой студии существует только с extra `studio`; ядро пайплайна проверяется
# и без него, поэтому отсутствующий fastapi — это пропуск, а не ошибка.
fastapi = pytest.importorskip("fastapi", reason="studio extras не установлены")
HTTPException = fastapi.HTTPException
JSONResponse = fastapi.responses.JSONResponse
Request = fastapi.Request

from translator import support  # noqa: E402
from translator.studio import server  # noqa: E402
from translator.studio.library import BookEntry  # noqa: E402


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Ссылка собирается без живого сервера и без nvidia-smi."""
    monkeypatch.setattr(support, "gpu_line", lambda: "RTX 3090, свободно 21000 из 24576 MiB")
    monkeypatch.setattr(support, "llama_version", lambda binary="": "b12974 (72a780e6)")


def _error_job(monkeypatch) -> object:
    monkeypatch.setattr(server.library, "resolve", lambda book_id: None)
    with server.MANAGER._lock:
        job = server.MANAGER._create(
            "translate", SimpleNamespace(id="book", path="D:/in/book.epub", title="Book")
        )
    job.status = "error"
    job.error = "llama-server не поднялся\nпроверьте VRAM"
    job.meta = {
        "model": "gemma4-31b",
        "chapters": 2,
        "think": False,
        "build_memory": False,
        "memory_missing": True,
    }
    job.emit("чанк 3 не отвечал")
    return job


def test_issue_endpoint_builds_the_report_from_the_snapshot(monkeypatch):
    job = _error_job(monkeypatch)
    try:
        result = server.job_issue(job.id, open_browser=False)
    finally:
        server.MANAGER._jobs.pop(job.id, None)

    assert result["opened"] is False
    assert len(result["url"]) <= support.URL_LIMIT
    query = urllib.parse.parse_qs(urllib.parse.urlparse(result["url"]).query)
    body = query["body"][0]
    assert (
        'translator translate "Book" --model gemma4-31b --limit-chapters 2 --no-think --no-memory'
        in body
    )
    assert "llama-server не поднялся" in body and "чанк 3 не отвечал" in body
    assert "| Видеокарта | RTX 3090, свободно 21000 из 24576 MiB |" in body
    assert query["title"] == ["llama-server не поднялся"]


def test_issue_endpoint_opens_the_browser_only_when_allowed(monkeypatch):
    job = _error_job(monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr(support, "open_in_browser", lambda url: opened.append(url) or True)
    try:
        result = server.job_issue(job.id, open_browser=True)
    finally:
        server.MANAGER._jobs.pop(job.id, None)
    assert result["opened"] is True and len(opened) == 1


def test_issue_endpoint_without_error_text_still_returns_a_url(monkeypatch):
    job = _error_job(monkeypatch)
    job.error = None
    job.meta = {}
    try:
        result = server.job_issue(job.id, open_browser=False)
    finally:
        server.MANAGER._jobs.pop(job.id, None)
    query = urllib.parse.parse_qs(urllib.parse.urlparse(result["url"]).query)
    assert "без текста ошибки" in query["body"][0]
    assert query["title"] == ["Задача завершилась без текста ошибки — см. журнал."]


def test_book_open_memory_requires_a_file_that_belongs_to_the_book(tmp_path, monkeypatch):
    """Кнопка «открыть память» отдаёт только файл, чей владелец подтверждён.

    Старое имя без формата общее для одноимённых книг разных форматов: пока
    поле `source` не подтверждает книгу, открытие отвечает 404 — иначе правки
    улетели бы в память чужой книги.
    """
    monkeypatch.setattr("translator.memory.analyzer.PROJECT_ROOT", tmp_path)
    memory_dir = tmp_path / "data" / "memory"
    memory_dir.mkdir(parents=True)
    shelf = tmp_path / "in"
    shelf.mkdir()
    book = shelf / "Alpha.epub"
    book.write_bytes(b"epub")
    entry = BookEntry(
        id="alpha", path=str(book), title="Alpha", author="", size=4, target_lang="ru"
    )
    monkeypatch.setattr(server.library, "resolve", lambda book_id: entry)

    with pytest.raises(HTTPException) as not_built:
        server.book_open("alpha", {"target": "memory"})
    assert not_built.value.status_code == 404

    legacy = memory_dir / "Alpha.ru.yaml"
    legacy.write_text("source: Alpha.docx\n", encoding="utf-8")
    with pytest.raises(HTTPException) as foreign:
        server.book_open("alpha", {"target": "memory"})
    assert foreign.value.status_code == 404

    opened: list[object] = []
    monkeypatch.setattr(server.os, "startfile", lambda path: opened.append(path), raising=False)
    legacy.write_text("source: Alpha.epub\n", encoding="utf-8")
    result = server.book_open("alpha", {"target": "memory"})
    assert opened == [legacy]
    assert result == {"opened": str(legacy)}


def _request(method: str, headers: dict[str, str]) -> Request:
    scope = {
        "type": "http",
        "method": method,
        "path": "/api/queue/clear",
        "headers": [
            (name.lower().encode("latin-1"), value.encode("latin-1"))
            for name, value in headers.items()
        ],
        "query_string": b"",
    }
    return Request(scope)


async def _guard(method: str, headers: dict[str, str]):
    passed = JSONResponse({"passed": True})

    async def call_next(_request):
        return passed

    return await server._local_host_guard(_request(method, headers), call_next)


def test_foreign_origin_cannot_change_state():
    """CORS закрывает только чтение ответа — простой POST долетел бы без префлайта.

    Страница с чужого сайта могла снять очередь или остановить задачу:
    браузер не даёт ей прочитать ответ, но сам запрос выполняется. Origin
    подделать скриптом нельзя, поэтому чужой отправляем подальше.
    """
    response = asyncio.run(
        _guard("POST", {"origin": "https://evil.example", "host": "127.0.0.1:8765"})
    )
    assert response.status_code == 403


def test_state_change_passes_for_own_origin_and_headless_clients():
    for headers in (
        {"origin": "http://127.0.0.1:8765", "host": "127.0.0.1:8765"},
        {"origin": "http://localhost:5173", "host": "localhost:5173"},  # dev через прокси Vite
        {"host": "127.0.0.1:8765"},  # curl и прямой вызов — Origin не ставят
    ):
        response = asyncio.run(_guard("POST", headers))
        assert response.status_code == 200
        assert json.loads(response.body) == {"passed": True}

    # чтение чужому Origin не запрещаем: ответ браузер ему всё равно не отдаст
    response = asyncio.run(_guard("GET", {"origin": "https://evil.example", "host": "127.0.0.1:8765"}))
    assert response.status_code == 200


def test_unknown_job_is_rejected():
    with pytest.raises(HTTPException) as err:
        server.job_issue("нет-такой")
    assert err.value.status_code == 404


def _entry(output: str | None = None) -> BookEntry:
    return BookEntry(
        id="book",
        path="D:/in/Book.epub",
        title="Book",
        author="",
        size=1,
        target_lang="ru",
        output=output,
    )


def test_issue_command_mirrors_the_buttons_settings():
    assert server._issue_command({"kind": "audit"}, {}, _entry(), "Book.epub") == (
        'translator audit "Book.epub"'
    )
    assert server._issue_command(
        {"kind": "audit"}, {}, _entry("D:/out/Book.ru.epub"), "Book.epub"
    ) == 'translator audit "Book.epub" "Book.ru.epub"', "аудит без второго пути не повторить"
    meta = {
        "target_lang": "ru",
        "model": "gemma4-31b",
        "chapters": 3,
        "think": False,
        "build_memory": False,
        "memory_missing": True,
    }
    assert server._issue_command({"kind": "translate"}, meta, None, "Book.epub") == (
        'translator translate "Book.epub" --to ru --model gemma4-31b --limit-chapters 3 '
        "--no-think --no-memory"
    )


def test_issue_command_for_fix_collects_the_resolved_meta():
    """Репорт правки собирается из разрешённых фактов meta, а не сырых опций карточки.

    Раннер `fix` пишет в meta модель, think, dry-run и путь репорта до запуска
    дочернего CLI — команда в issue совпадает с той, что реально была запущена.
    """
    meta = {
        "model": "translategemma-27b",
        "think": True,
        "dry_run": True,
        "report": "data/studio/book.ru.selected.json",
    }
    assert server._issue_command({"kind": "fix"}, meta, _entry("D:/out/Book.ru.epub"), "Book.epub") == (
        'translator fix "Book.epub" --output "Book.ru.epub" '
        '--report "data/studio/book.ru.selected.json" '
        "--model translategemma-27b --think --dry-run"
    )


def test_issue_command_for_memory_names_the_glossary_command():
    """Память строит дочерний `translator glossary` — репорт должен звать его же."""
    meta = {
        "model": "gemma4-31b",
        "source_lang": "en",
        "target_lang": "uk",
        "fresh": True,
        "think": True,
    }
    assert server._issue_command({"kind": "memory"}, meta, None, "Book.epub") == (
        'translator glossary "Book.epub" --model gemma4-31b --from en --to uk --fresh --think'
    )


def test_issue_command_keeps_no_memory_only_when_memory_was_missing():
    """build_memory=False не отключает подмешивание существующей памяти.

    Раннер перевода подмешивает готовую память независимо от флага сборки:
    --no-memory в репорте при существующей памяти предлагал бы прогон,
    теряющий имена персонажей.
    """
    meta = {"target_lang": "ru", "build_memory": False}
    assert "--no-memory" not in server._issue_command(
        {"kind": "translate"}, meta, None, "Book.epub"
    )
    meta["memory_missing"] = True
    assert "--no-memory" in server._issue_command({"kind": "translate"}, meta, None, "Book.epub")


# --- замечания аудита -> форма «Качество перевода» -----------------------


REPORT = {
    "checked_blocks": 512,
    "glossary_coverage": 0.9,
    "glossary": [{"original": "deep work", "translation": "глубокая работа", "kind": "term"}],
    "findings": [
        {
            "chapter": 7, "block": 6, "kind": "числа", "severity": "error",
            "detail": "пропали числа: 1945",
            "source": "In 1945 he left the city for good",
            "target": "В 1945 он навсегда уехал из города",
        },
        {
            "chapter": 7, "block": 9, "kind": "длина", "severity": "warning",
            "detail": "слишком короткий перевод (x0.31)",
            "source": "A long paragraph of the book", "target": "Короткий абзац",
        },
        {
            "chapter": 12, "block": 2, "kind": "числа", "severity": "error",
            "detail": "пропали числа: 3",
            "source": "Three days later", "target": "Три дня спустя",
        },
    ],
}


def _quality(monkeypatch, keys=None, report=REPORT, run=None, memory=None):
    entry = BookEntry(
        id="book", path="D:/books/Deep Work.epub", title="Deep Work", author="",
        size=1, target_lang="ru", run=run if run is not None else {"model": "gemma4-31b"},
        memory=memory,
    )
    monkeypatch.setattr(server.library, "resolve", lambda book_id: entry)
    monkeypatch.setattr(server.library, "audit_report", lambda book_id: report)
    return server.book_quality_issue("book", {"keys": keys} if keys else {}, open_browser=False)


def _query(url: str) -> dict[str, list[str]]:
    return urllib.parse.parse_qs(urllib.parse.urlparse(url).query)


def test_quality_issue_lists_findings_without_book_text(monkeypatch):
    result = _quality(monkeypatch)
    assert result["count"] == 3 and result["opened"] is False
    assert len(result["url"]) <= support.URL_LIMIT
    query = _query(result["url"])
    assert query["template"] == ["translation-quality.yml"]
    assert query["labels"] == ["translation-quality"]
    assert query["model"] == ["gemma4-31b"]
    assert "длина ×1, числа ×2" in query["stage"][0]
    assert "главы 8, 13" in query["stage"][0]
    assert "покрытие глоссария 90%" in query["stage"][0]
    assert "Book Memory не собрана" in query["stage"][0]
    assert query["title"] == ["Качество перевода: Deep Work.epub"]
    assert "пропали числа: 1945" not in query["audit"][0], (
        "формулировка замечания повторяет фрагмент книги"
    )
    assert query["audit"][0].startswith("гл. 8, абзац 7 · числа\n")
    for secret in ("In 1945 he left", "навсегда уехал", "Три дня спустя", "D:/books"):
        assert secret not in result["url"]


def test_quality_issue_follows_the_selection(monkeypatch):
    result = _quality(monkeypatch, keys=["12:2"])
    query = _query(result["url"])
    assert result["count"] == 1
    assert query["audit"][0] == "гл. 13, абзац 3 · числа"
    assert "числа ×1" in query["stage"][0]


def test_quality_issue_mentions_a_fresh_memory(monkeypatch):
    result = _quality(monkeypatch, run=None, memory={"names": 12})
    assert "Book Memory собрана" in _query(result["url"])["stage"][0]


def test_quality_issue_without_audit_is_not_found(monkeypatch):
    with pytest.raises(HTTPException) as err:
        _quality(monkeypatch, report=None)
    assert err.value.status_code == 404


def test_quality_issue_rejects_stale_selection(monkeypatch):
    with pytest.raises(HTTPException) as err:
        _quality(monkeypatch, keys=["99:99"])
    assert err.value.status_code == 400
