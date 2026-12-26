from __future__ import annotations

import json
import os
import urllib.parse
from types import SimpleNamespace

from translator import cli, support

CFG = SimpleNamespace(
    llama_url="http://127.0.0.1:8081",
    llama_bin="F:/llama/bin/llama-server.exe",
    model="translategemma-27b",
    num_ctx=4096,
    parallel=3,
    models={"translategemma-27b": {"ctx": 8192, "parallel": 2, "file": "F:/llama/models/tg.gguf"}},
)


def _offline(monkeypatch):
    """Отчёт собирается без сервера и без nvidia-smi: тесты не ходят в сеть."""
    monkeypatch.setattr(support, "gpu_line", lambda: "RTX 3090, свободно 21000 из 24576 MiB")
    monkeypatch.setattr(support, "llama_version", lambda binary="": "b12974 (72a780e6)")


# --- приватность ---------------------------------------------------------


def test_scrub_paths_leaves_only_the_file_name():
    text = "Не удалось открыть D:\\Users\\Andrew\\Books\\My Secret\\book.epub: нет такого"
    assert support.scrub_paths(text) == "Не удалось открыть book.epub: нет такого"


def test_scrub_paths_handles_paths_without_an_extension():
    text = "пишу в D:\\translator\\data\\reports и D:/tm.sqlite.lock"
    out = support.scrub_paths(text)
    assert "translator" not in out and "Users" not in out
    assert "reports" in out and "tm.sqlite.lock" in out


def test_scrub_paths_keeps_non_path_text():
    assert support.scrub_paths("модель не найдена: gemma4:31b") == "модель не найдена: gemma4:31b"


def test_scrub_paths_leaves_urls_alone():
    text = "llama-server b12974 на http://127.0.0.1:8081 и https://example.com/docs"
    assert support.scrub_paths(text) == text


def test_scrub_paths_strips_unc_and_machine_files():
    """Сетевые пути и машинные файлы с пробелами в имени — тоже пути.

    Расширение было только у книг: путь к GGUF с пробелом обрезался по
    первому слову и оставлял в тексте половину имени.
    """
    text = "нет модели F:\\llama\\models\\My Model.gguf и нет \\\\NAS\\books\\In Death.epub"
    out = support.scrub_paths(text)
    assert out == "нет модели My Model.gguf и нет In Death.epub"
    assert "F:" not in out and "NAS" not in out
    assert support.scrub_paths("C:\\Program Files\\llama\\llama-server.exe --version") == (
        "llama-server.exe --version"
    )


# --- тело и ссылка issue -------------------------------------------------


def test_issue_body_follows_the_bug_template():
    body = support.issue_body(
        command='translator translate "book.epub" --to ru',
        error="llama-server недоступен",
        detail="гл. 3, абзац 2: не переведено",
        env={"Модель": "translategemma-27b", "ОС": "Windows 11"},
        book="D:\\input\\Chris Carter - I Am Death.epub",
    )
    for field in ("**Что произошло**", "**Команда целиком**", "**Вывод программы**", "**Окружение**"):
        assert field in body
    assert "| Модель | translategemma-27b |" in body
    assert "Chris Carter - I Am Death.epub" in body and "D:\\input" not in body
    assert "текст книги не прикладывается" in body


def test_nested_backticks_do_not_break_the_fence():
    body = support.issue_body(command="translator x", error="сломано ``` внутри", env={})
    assert "````\nсломано ``` внутри\n````" in body


def test_issue_url_stays_under_the_browser_limit():
    detail = "\n".join(f"гл. {i}, абзац {i}: не переводится совсем долго" for i in range(4000))
    body = support.issue_body(
        command="translator translate book.epub --to ru",
        error="Пала глава",
        detail=detail,
        env={"ОС": "Windows 11", "Видеокарта": "RTX 3090"},
    )
    url = support.issue_url(title="Пала глава", body=body)
    assert url.startswith(f"{support.ISSUE_URL}?")
    assert len(url) <= support.URL_LIMIT
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert query["labels"] == ["bug"]
    assert query["title"] == ["Пала глава"]
    assert "**Окружение**" in query["body"][0]
    assert "| Видеокарта | RTX 3090 |" in query["body"][0]
    assert query["body"][0].count("```") % 2 == 0


def test_empty_title_falls_back_to_a_placeholder():
    url = support.issue_url(title="   ", body="тело")
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert query["title"] == ["Ошибка в translator"]


def test_issue_url_shrinks_long_cyrillic_error_and_keeps_environment():
    """Урезание меряется закодированным URL, а не символами текста.

    2000 кириллических букв в query — это около 12 тысяч знаков: прежний
    финальный fallback оставлял ссылку длиннее лимита браузера.
    """
    error = "Ошибка " + "ё" * 4000
    body = support.issue_body(
        command="translator translate Book.epub --to ru",
        error=error,
        env={"ОС": "Windows 11", "Видеокарта": "RTX 3090"},
    )
    url = support.issue_url(title="Ошибка " + "ё" * 200, body=body)
    assert len(url) <= support.URL_LIMIT
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert "| Видеокарта | RTX 3090 |" in query["body"][0], "окружение выживает любое урезание"
    assert len(query["title"][0]) <= 100


def test_issue_url_scrubs_the_title():
    """Заголовок собирается из текста ошибки, где бывают машинные пути."""
    url = support.issue_url(title="Ошибка: F:\\llama\\models\\My Model.gguf не найден", body="body")
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert query["title"] == ["Ошибка: My Model.gguf не найден"]
    assert "F:" not in urllib.parse.unquote(url)


# --- окружение -----------------------------------------------------------


def test_environment_reports_the_model_that_actually_ran(monkeypatch):
    _offline(monkeypatch)
    env = support.environment(CFG, model="translategemma-27b")
    assert env["Модель"].startswith("translategemma-27b")
    # ctx и parallel берутся из профиля: с ними сервер реально поднялся.
    assert "ctx 8192" in env["Модель"] and "parallel 2" in env["Модель"]
    assert "tg.gguf" in env["Модель"], "название GGUF объясняет расхождение качества"
    assert env["llama.cpp"] == "b12974 (72a780e6) на http://127.0.0.1:8081"
    # Инвариант 17: путь к бинарнику в отчёт не попадает, только имя файла.
    assert env["Бинарник"] == "llama-server.exe"
    assert env["Видеокарта"].startswith("RTX 3090")
    assert env["Python"] and env["translator"]


def test_environment_without_a_profile_falls_back_to_the_config(monkeypatch):
    monkeypatch.setattr(support, "gpu_line", lambda: "RTX 3090, свободно 21000 из 24576 MiB")
    plain = SimpleNamespace(llama_url="http://127.0.0.1:8081", llama_bin="", model="m", num_ctx=4096, parallel=3)
    env = support.environment(plain, model="m")
    assert "ctx 4096" in env["Модель"] and "parallel 3" in env["Модель"]
    # Пустой llama_bin: версию определить нечем, но отчёт обязан собраться и без неё.
    assert "не определён" in env["llama.cpp"]
    assert env["Бинарник"] == "llama_bin не задан"


def test_version_prefers_the_build_number_over_the_semver():
    parse = support._parse_version
    assert parse("version: 1.1.0-dev (build 12974, commit 72a780e6a)") == "b12974 (72a780e6)"
    assert parse("version: b11598 (8a22f44a1)") == "b11598 (8a22f44a)"
    assert parse("version: 5.4.3") == "5.4.3"
    assert parse("") == ""


def test_os_line_prefers_windows_11_over_the_release_number(monkeypatch):
    monkeypatch.setattr(support.platform, "system", lambda: "Windows")
    monkeypatch.setattr(support.platform, "release", lambda: "10")

    monkeypatch.setattr(support, "windows_build", lambda: 26200)
    assert support.os_line() == "Windows 11 (сборка 26200)"
    monkeypatch.setattr(support, "windows_build", lambda: 19045)
    assert support.os_line() == "Windows 10 (сборка 19045)"
    monkeypatch.setattr(support, "windows_build", lambda: 0)
    assert support.os_line() == "Windows 10"

    monkeypatch.setattr(support.platform, "system", lambda: "Linux")
    monkeypatch.setattr(support.platform, "release", lambda: "6.8")
    assert support.os_line() == "Linux 6.8"


def test_windows_build_falls_back_to_platform_version(monkeypatch):
    monkeypatch.setattr(support.sys, "getwindowsversion", lambda: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(support.platform, "version", lambda: "10.0.26200")
    assert support.windows_build() == 26200


def test_report_command_is_copy_paste_ready():
    assert support.report_command('нет "файла"') == 'translator report --text "нет \\"файла\\""'


def test_last_log_lines_keeps_only_the_tail():
    lines = [{"t": ""}] + [{"t": f"чанк {i} готов"} for i in range(40)]
    kept = support.last_log_lines(lines).splitlines()
    assert kept == [f"чанк {i} готов" for i in range(40 - support.DETAIL_LINES, 40)]


def test_last_log_lines_drops_lines_with_book_fragments():
    """Хвост журнала для issue без абзацев книги.

    Замечания с формулировками («пропали числа: 1945»), примеры аудит-отчёта
    и худшие совпадения глоссария печатались для локального экрана; в issue
    идут операционные строки, конкретику человек добавляет сам.
    """
    lines = [
        {"t": "Запускаю llama-server под модель «m»"},
        {"t": "  ! гл. 8, абзац 7: пропали числа: 1945"},
        {"t": "  гл. 9, абзац 1: числа — лишние числа: 3"},
        {"t": "      исходник: SECRET PARAGRAPH"},
        {"t": "      перевод: СЕКРЕТНЫЙ АБЗАЦ"},
        {"t": "  deep work → «глубокая работа»: 1/2"},
        {"t": "Глоссарий, худшие совпадения:"},
        {"t": "Аудит: ошибок 2"},
    ]
    tail = support.last_log_lines(lines)
    assert "1945" not in tail and "SECRET" not in tail and "СЕКРЕТНЫЙ" not in tail
    assert "глубокая работа" not in tail
    assert "Запускаю llama-server" in tail
    assert "Аудит: ошибок 2" in tail
    assert "худшие совпадения" in tail


# --- журнал прогона ------------------------------------------------------


def test_run_command_rebuilds_a_repeatable_call():
    run = {
        "command": "translate",
        "source": "D:/books/Book.epub",
        "target_lang": "ru",
        "model": "gemma4-31b",
        "limit_chapters": 3,
    }
    assert cli._run_command(run) == (
        "translator translate Book.epub --to ru --model gemma4-31b --limit-chapters 3"
    )


def test_run_issues_never_carries_book_text(tmp_path):
    log = tmp_path / "book.issues.jsonl"
    records = [
        {"chapter": 8, "block": 6, "message": "не переведено", "source": "Тайная фраза книги."},
        {"chapter": 9, "block": 0, "message": "пропало 2 блока", "source": "Ещё текст."},
        "не json вообще",
    ]
    log.write_text("\n".join(json.dumps(r, ensure_ascii=False) if isinstance(r, dict) else r for r in records), encoding="utf-8")

    out = cli._run_issues({"issues_file": str(log)})
    assert out == "гл. 9, абзац 7: не переведено\nгл. 10, абзац 1: пропало 2 блока"
    assert "Тайная" not in out


def test_latest_run_picks_the_newest_log(tmp_path, monkeypatch):
    for name, stamp, model in (("old.run.json", 1_000_000, "a"), ("new.run.json", 2_000_000, "b")):
        path = tmp_path / name
        path.write_text(json.dumps({"model": model}), encoding="utf-8")
        os.utime(path, (stamp, stamp))
    monkeypatch.setattr(cli, "reports_dir", lambda: tmp_path)
    assert cli._latest_run()["model"] == "b"


def test_run_note_skips_fields_the_log_does_not_have():
    note = cli._run_note({"started": "2026-12-07T10:00:00", "stats": {"segments": 120, "failed": 0}})
    assert "сегментов 120" in note and "не переведено 0" in note
    assert "None" not in note
    assert "Журналов прогона нет" in cli._run_note({})


# --- качество перевода ---------------------------------------------------


def test_findings_list_keeps_only_location_and_kind():
    """Формулировка замечания — это фрагмент книги: числа, пара термина, ссылка.

    В публичную форму идут адрес и вид замечания; конкретику человек
    добавляет сам, глядя на локальную вкладку «Качество».
    """
    findings = [
        {"chapter": 7, "block": 6, "kind": "числа", "detail": "пропали числа: 1945",
         "source": "In 1945 he left.", "target": "В 1945 он уехал."},
        {"chapter": 3, "block": -1, "kind": "структура", "detail": "блоков стало меньше"},
        {"chapter": 9, "block": 1, "kind": "длина", "detail": "x" * 400},
    ]
    out = support.findings_list(findings)
    assert out.splitlines() == [
        "гл. 8, абзац 7 · числа",
        "гл. 4 · структура",
        "гл. 10, абзац 2 · длина",
    ]
    assert "1945" not in out and "In 1945" not in out and "блоков стало меньше" not in out


def test_findings_list_caps_the_report_and_counts_the_rest():
    findings = [{"chapter": 0, "block": i, "kind": "длина", "detail": "x"} for i in range(40)]
    out = support.findings_list(findings)
    assert len(out.splitlines()) == support.LOCATION_LINES + 1
    assert "и ещё 15" in out


def test_quality_url_fills_the_form_fields():
    url = support.quality_url(
        book="D:\\books\\Book.epub",
        model="translategemma-27b",
        stage="Студия, `translator audit`: замечаний 2 (числа ×2), главы 8.",
        findings="гл. 8, абзац 7 · числа: пропали числа: 1945",
    )
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert query["template"] == ["translation-quality.yml"]
    assert query["labels"] == ["translation-quality"]
    assert query["model"] == ["translategemma-27b"]
    assert "гл. 8, абзац 7" in query["audit"][0]
    assert query["title"] == ["Качество перевода: Book.epub"]
    assert "D:\\books" not in url
    # Фрагмент книги и «как правильно» человек вставляет сам.
    assert "fragment" not in query and "expected" not in query


def test_quality_url_trims_the_findings_when_too_long():
    findings = "\n".join(f"гл. {i}, абзац {i}: очень длинная формулировка замечания" for i in range(200))
    url = support.quality_url(book="b.epub", model="m", stage="этап", findings=findings)
    assert len(url) <= support.URL_LIMIT
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert query["model"] == ["m"] and query["stage"] == ["этап"]


def test_quality_url_survives_long_stage_and_findings():
    """Сводка этапа урезается следом за списком, и по закодированной длине."""
    stage = "Студия, `translator audit`: " + "ж" * 3000
    findings = "\n".join(f"гл. {i}, абзац {i} · числа" for i in range(500))
    url = support.quality_url(
        book="Book.epub", model="translategemma-27b", stage=stage, findings=findings
    )
    assert len(url) <= support.URL_LIMIT
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert query["model"] == ["translategemma-27b"]
    assert query["template"] == ["translation-quality.yml"]
    assert query["labels"] == ["translation-quality"]


# --- CLI -----------------------------------------------------------------


def test_report_command_prints_a_url_and_does_not_open_without_flag(tmp_path, monkeypatch, capsys):
    _offline(monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr(support, "open_in_browser", lambda url: opened.append(url) or True)
    monkeypatch.setattr(cli, "reports_dir", lambda: tmp_path)

    assert cli.main(["report", "--text", "Упала на главе 12", "--no-open"]) == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith(f"{support.ISSUE_URL}?") and opened == []

    assert cli.main(["report", "--text", "Упала на главе 12"]) == 0
    captured = capsys.readouterr()
    assert "Открыли браузер" in captured.out and len(opened) == 1
    query = urllib.parse.parse_qs(urllib.parse.urlparse(captured.out.splitlines()[0]).query)
    assert "Упала на главе 12" in query["body"][0]


def test_caught_cli_error_offers_the_report_command(tmp_path, capsys):
    broken = tmp_path / "broken.epub"
    broken.write_bytes(b"not a zip archive")
    assert cli.main(["translate", str(broken), "--no-tm"]) == 1
    assert "translator report --text" in capsys.readouterr().err
