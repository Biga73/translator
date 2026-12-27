"""ctx и слоты сервера берутся из профиля выбранной модели (инварианты 9 и 16).

Раньше `_llm_client` всегда получал явные глобальные дефолты конфига, поэтому
`--model gemma4-31b` поднимал три слота по 4096 вместо задокументированных одного
слота по 8192. Раннер же берёт число чанков в полёте из `cfg.parallel`, так что
оба значения обязаны приходить из профиля — если человек не передал флаг явно.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

import translator.cli as cli
from translator.cli import main
from translator.config import Config, load_config, server_spec
from translator.pipeline.runner import Stats
from translator.quality import runlog

from test_repair import FakeClient, prepare_book, write_book


class _SilentManager:
    """Менеджер-заглушка: порт свободен, подхвата нет.

    `_llm_client` после connect спрашивает `status()`, чтобы честно напечатать
    подхваченный сервер, — `object()` тут ловится AttributeError вместо теста.
    """

    def status(self) -> dict:
        return {"running": False}

BIG = "one-slot"     # профиль с жёстким потолком: один слот по 8192
FAST = "many-slots"  # профиль просит больше слотов, чем стоит в глобальном конфиге
BARE = "no-keys"     # профиль без ctx/parallel — наследует глобальные значения
TUNED = "knobs"      # профиль с подкрученным сервингом: KV, attention, спекуляция

GGUF_STUB = b"GGUF" + bytes(2048)  # файл проходит проверку заголовка в check/weights
EXE_STUB = b"MZ" + bytes(2048)


def make_config(tmp_path, **overrides) -> str:
    """Конфиг с существующими «GGUF» и профилями, заведомо отличающимися от глобалей."""
    models = {}
    for name, ctx, parallel in ((BIG, 8192, 1), (FAST, 2048, 4), (BARE, None, None), (TUNED, 4096, 2)):
        gguf = tmp_path / "models" / f"{name}.gguf"
        gguf.parent.mkdir(parents=True, exist_ok=True)
        gguf.write_bytes(GGUF_STUB)
        profile = {"file": str(gguf)}
        if ctx:
            profile["ctx"] = ctx
        if parallel:
            profile["parallel"] = parallel
        models[name] = profile
    draft = tmp_path / "models" / "knobs-draft.gguf"
    draft.write_bytes(GGUF_STUB)
    models[TUNED].update(
        {
            "draft": str(draft),
            "draft_n_max": 6,
            "kv_type": "f16",
            "flash_attn": "off",
            "gpu_layers": "12",
            "load_mode": "mmap",
            "extra_args": ["--no-mmap"],
        }
    )
    exe = tmp_path / "bin" / "llama-server.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(EXE_STUB)
    data = {
        "llama_bin": str(exe),
        "llama_port": 9099,
        "model": BIG,
        "glossary_model": BIG,
        "num_ctx": 1024,
        "parallel": 2,
        "models": models,
        "tm_path": str(tmp_path / "tm.sqlite3"),
    }
    data.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return str(path)


@pytest.fixture
def serving(monkeypatch):
    """Заглушка HTTP-слоя: собирает ServerSpec, которые CLI попросила поднять."""
    specs: list = []

    def fake_connect(spec, manager=None, **kwargs):
        specs.append(spec)
        return FakeClient()

    monkeypatch.setattr(cli, "connect", fake_connect)
    monkeypatch.setattr(cli, "get_manager", lambda **kwargs: _SilentManager())
    return specs


@pytest.fixture
def runner_parallel(monkeypatch):
    """Подсматривает cfg.parallel, с которым раннер реально собирает чанки.

    Клиент создаётся лениво, внутри прогона: профиль дописывает слоты в конфиг
    уже под его началом, поэтому честное значение — после вызова.
    """
    seen: list = []
    original = cli.translate_chapters

    def spy(selected, cfg, *args, **kwargs):
        result = original(selected, cfg, *args, **kwargs)
        seen.append(cfg.parallel)
        return result

    monkeypatch.setattr(cli, "translate_chapters", spy)
    return seen


@pytest.fixture
def logs(tmp_path, monkeypatch):
    """Журналы прогона — в тестовый каталог, а не в data/reports репозитория.

    Имена файлов при этом настоящие: `<имя>.<формат>.<язык>.*`, иначе тест не
    заметит, что книга с таким же stem в другом формате пишет в тот же журнал.
    """
    monkeypatch.setattr(runlog, "reports_dir", lambda: tmp_path)
    monkeypatch.setattr(cli, "reports_dir", lambda: tmp_path)
    return tmp_path


RUN = "book.epub.ru.run.json"


def test_translate_takes_ctx_and_slots_from_the_model_profile(tmp_path, logs, serving, runner_parallel):
    book = tmp_path / "book.epub"
    write_book(book, ["The one sentence is long enough to look like prose to the checks."])

    code = main(
        [
            "--config",
            make_config(tmp_path),
            "translate",
            str(book),
            "--out",
            str(tmp_path / "out.epub"),
            "--model",
            FAST,
            "--no-tm",
        ]
    )

    assert code == 0
    assert len(serving) == 1, "перевод обязан попросить ровно один сервер"
    spec = serving[0]
    assert spec.alias == FAST
    assert spec.parallel == 4, "слоты задаёт профиль, а не глобальный cfg.parallel"
    assert spec.ctx == 2048, "ctx задаёт профиль, а не глобальный cfg.num_ctx"
    # Инвариант 16: чанков в полёте ровно столько, сколько слотов у сервера.
    assert runner_parallel == [spec.parallel]


def test_explicit_cli_flags_beat_the_profile(tmp_path, logs, serving, runner_parallel):
    book = tmp_path / "book.epub"
    write_book(book, ["The one sentence is long enough to look like prose to the checks."])

    code = main(
        [
            "--config",
            make_config(tmp_path),
            "translate",
            str(book),
            "--out",
            str(tmp_path / "out.epub"),
            "--model",
            BIG,
            "--parallel",
            "2",
            "--ctx",
            "6000",
            "--no-tm",
        ]
    )

    assert code == 0
    assert serving[0].parallel == 2
    assert serving[0].ctx == 6000
    assert runner_parallel == [2], "флаг обязан дойти и до раннера"


def test_profile_without_keys_inherits_the_global_values(tmp_path, logs, serving, runner_parallel):
    book = tmp_path / "book.epub"
    write_book(book, ["The one sentence is long enough to look like prose to the checks."])
    config = make_config(tmp_path)

    code = main(
        [
            "--config",
            config,
            "translate",
            str(book),
            "--out",
            str(tmp_path / "out.epub"),
            "--model",
            BARE,
            "--no-tm",
        ]
    )

    assert code == 0
    cfg = load_config(Path(config))
    assert serving[0].ctx == cfg.num_ctx == 1024
    assert serving[0].parallel == cfg.parallel == 2
    assert runner_parallel == [2]


def test_llm_client_writes_the_resolved_slots_back_into_the_config(tmp_path, serving):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf")
    cfg = Config(
        models={BIG: {"file": str(gguf), "ctx": 8192, "parallel": 1}},
        num_ctx=4096,
        parallel=3,
        llama_port=9099,
    )

    cli._llm_client(cfg, BIG)

    assert serving[0].parallel == 1
    assert serving[0].ctx == 8192
    assert cfg.parallel == 1, "нитей у раннера должно быть столько же, сколько слотов"


class _AdoptingManager:
    def __init__(self, state: dict):
        self.state = state

    def status(self) -> dict:
        return dict(self.state)


def _ported_cfg(tmp_path) -> Config:
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf")
    return Config(
        models={BIG: {"file": str(gguf), "ctx": 8192, "parallel": 1}},
        num_ctx=4096,
        parallel=3,
        llama_port=9099,
    )


def test_llm_client_announces_the_server_it_adopted(tmp_path, monkeypatch, capsys, serving):
    """Вахта от умершего запуска — не авария, но прогон обязан видеть чужой процесс."""
    monkeypatch.setattr(
        cli,
        "get_manager",
        lambda **kwargs: _AdoptingManager(
            {
                "running": True,
                "adopted": True,
                "alias": BIG,
                "build": "b12974-72a780e6a",
                "ctx": 8192,
                "parallel": 5,
            }
        ),
    )

    cli._llm_client(_ported_cfg(tmp_path), BIG)

    out = capsys.readouterr().out
    assert "Сервер уже стоял на порту 9099" in out, out
    assert "b12974-72a780e6a" in out and "слотов 5" in out and "ctx на слот 8192" in out
    assert "работаю с ним" in out


def test_llm_client_says_nothing_about_adoption_for_its_own_server(
    tmp_path, monkeypatch, capsys, serving
):
    monkeypatch.setattr(cli, "get_manager", lambda **kwargs: _AdoptingManager({"running": True}))

    cli._llm_client(_ported_cfg(tmp_path), BIG)

    out = capsys.readouterr().out
    assert "Сервер уже стоял" not in out, out
    assert f"Сервер: {BIG}" in out


def test_memory_and_glossary_keep_their_single_slot(tmp_path, serving):
    """Инвариант 12: материал идёт целиком, поэтому один слот и запас по ctx."""
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf")
    cfg = Config(
        models={BIG: {"file": str(gguf), "ctx": 8192, "parallel": 1}},
        num_ctx=4096,
        parallel=3,
        llama_port=9099,
    )

    cli._llm_client(cfg, BIG, num_ctx=max(cfg.num_ctx, 16384), parallel=1)

    assert serving[0].parallel == 1
    assert serving[0].ctx == 16384


def test_eval_stays_serial_even_when_the_profile_asks_for_slots(tmp_path, serving):
    seen: list = []
    monkey = pytest.MonkeyPatch()
    monkey.setattr(cli, "load_testbooks", lambda directory, only=None: [])
    monkey.setattr(cli, "run_eval", lambda cases, cfg, client: seen.append(cfg.parallel))
    monkey.setattr(cli, "format_report", lambda report: "отчёт")
    monkey.setattr(cli, "markdown_report", lambda report: "# отчёт")
    monkey.setattr(cli, "report_dict", lambda report: {})
    monkey.setattr(cli, "connect", lambda spec, manager=None, **kwargs: serving.append(spec) or FakeClient())
    monkey.setattr(cli, "get_manager", lambda **kwargs: _SilentManager())
    try:
        code = main(
            [
                "--config",
                make_config(tmp_path),
                "eval",
                "--model",
                FAST,
                "--out",
                str(tmp_path / "eval"),
            ]
        )
    finally:
        monkey.undo()

    assert code == 0
    assert serving[0].parallel == 1, "замеры обязаны оставаться сопоставимыми с прежними"
    assert seen == [1]


def test_fix_adopts_the_profile_of_the_model_from_the_run_log(tmp_path, logs, serving, runner_parallel):
    source, output, database, _blocks, _second, _report, report_json = prepare_book(tmp_path)
    (logs / RUN).write_text(
        json.dumps(
            {
                "model": BIG,
                "think": None,
                "tm": str(database),
                "source": str(source),
                "source_lang": "en",
                "target_lang": "ru",
                "glossary": None,
                "memory": None,
            }
        ),
        encoding="utf-8",
    )

    code = main(
        [
            "--config",
            make_config(tmp_path, model=BARE),
            "fix",
            str(source),
            "--output",
            str(output),
            "--db",
            str(database),
            "--report",
            str(report_json),
            "--kinds",
            "не переведено",
        ]
    )

    assert code == 0
    assert serving[0].alias == BIG, "правка чинит той же моделью, что переводила"
    assert serving[0].parallel == 1
    assert serving[0].ctx == 8192
    assert runner_parallel == [1]


def test_models_and_check_print_the_profile_values(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_live_server", lambda cfg: {"state": "down", "alias": "", "file": ""})
    config = make_config(tmp_path)

    assert main(["--config", config, "models"]) == 0
    printed = capsys.readouterr().out
    assert re.search(rf"{BIG} — \S+ \(.*\), шаблон: нет, draft: нет, ctx 8192×1", printed), printed
    assert re.search(rf"{FAST} — .*ctx 2048×4", printed), printed
    assert re.search(rf"{BARE} — .*ctx 1024×2", printed), "профиль без ключей наследует глобали"

    assert main(["--config", config, "check"]) == 0
    checked = capsys.readouterr().out
    assert f"Перевод: '{BIG}' — 1 × ctx 8192 (всего 8192), источник: профиль" in checked
    assert "Проблемы:" not in checked


def test_check_names_the_source_when_the_profile_is_silent(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_live_server", lambda cfg: {"state": "down", "alias": "", "file": ""})
    # 4096 × 5 слотов = 20480 токенов контекста — на 24 ГБ KV-память вытеснит слои.
    config = make_config(tmp_path, model=BARE, num_ctx=4096, parallel=5)

    assert main(["--config", config, "check"]) == 0
    printed = capsys.readouterr().out
    assert "Перевод: 'no-keys' — 5 × ctx 4096 (всего 20480)" in printed, printed
    assert "глобальные num_ctx/parallel — профиль их не задаёт" in printed, printed
    assert "Внимание:" in printed and "20480" in printed, printed


def test_dry_run_never_touches_the_llm_layer(tmp_path, logs, monkeypatch):
    def no_client(*args, **kwargs):  # pragma: no cover - вызов означает провал теста
        pytest.fail("dry-run обязан вернуться до поднятия llama-server")

    monkeypatch.setattr(cli, "_llm_client", no_client)
    monkeypatch.setattr(cli, "load_testbooks", lambda directory, only=None: [])
    book = tmp_path / "book.epub"
    write_book(book, ["The one sentence is long enough to look like prose to the checks."])
    common = ["--config", make_config(tmp_path)]

    assert main([*common, "translate", str(book), "--dry-run", "--no-tm"]) == 0
    assert main([*common, "memory", str(book), "--dry-run"]) == 0
    assert main([*common, "glossary", str(book), "--dry-run"]) == 0
    assert main([*common, "index", str(book), "--dry-run"]) == 0
    assert main([*common, "eval", "--dry-run"]) == 0


def test_fully_cached_book_builds_without_the_server(tmp_path, logs, monkeypatch):
    """Полный кэш памяти переводов — повторный запуск без модели: сборка выходит
    без поднятия llama-server, даже если весов на диске нет (auto-fix выключен)."""
    source, output, database, _blocks, _second, _report, _json = prepare_book(tmp_path)

    def no_server(*args, **kwargs):  # pragma: no cover - вызов означает провал теста
        pytest.fail("повторный запуск обязан обойтись без llama-server")

    monkeypatch.setattr(cli, "connect", no_server)
    monkeypatch.setattr(cli, "get_manager", lambda **kwargs: _SilentManager())

    code = main(
        [
            "--config",
            make_config(tmp_path, llama_bin=str(tmp_path / "missing" / "llama-server.exe")),
            "translate",
            str(source),
            "--out",
            str(tmp_path / "out2.epub"),
            "--db",
            str(database),
            "--no-auto-fix",
        ]
    )

    assert code == 0
    assert (tmp_path / "out2.epub").exists()
    record = json.loads((logs / RUN).read_text(encoding="utf-8"))
    assert record["stats"]["pending"] == 0
    assert record["stats"]["cached"] == 2


def test_server_spec_remains_the_single_resolver(tmp_path):
    cfg = load_config(Path(make_config(tmp_path)))
    assert server_spec(cfg, BIG).parallel == 1
    assert server_spec(cfg, BIG, parallel=3).parallel == 3
    assert server_spec(cfg, BARE).parallel == cfg.parallel == 2


def test_run_log_records_the_serving_mode_of_the_run(tmp_path, logs, serving):
    """Журнал без ctx, слотов и глубины черновика — метрика без условия замера."""
    book = tmp_path / "book.epub"
    write_book(book, ["The one sentence is long enough to look like prose to the checks."])

    code = main(
        [
            "--config",
            make_config(tmp_path),
            "translate",
            str(book),
            "--out",
            str(tmp_path / "out.epub"),
            "--model",
            TUNED,
            "--no-tm",
        ]
    )

    assert code == 0
    record = json.loads((logs / RUN).read_text(encoding="utf-8"))
    assert record["model"] == TUNED
    assert record["serving"] == {
        "ctx": 4096,
        "parallel": 2,
        "kv_type": "f16",
        "flash_attn": "off",
        "gpu_layers": "12",
        "load_mode": "mmap",
        "draft": "knobs-draft.gguf",
        "draft_n_max": 6,
        "template": None,
        "extra_args": ["--no-mmap"],
    }
    # Статистика — тот же формат, что публикует раннер: своя копия у CLI разъехалась
    # бы со студией, и по журналам нельзя было бы сравнить прогоны.
    assert set(record["stats"]) == set(Stats().as_dict())


def test_flags_beat_the_profile_in_the_run_log_too(tmp_path, logs, serving):
    book = tmp_path / "book.epub"
    write_book(book, ["The one sentence is long enough to look like prose to the checks."])

    code = main(
        [
            "--config",
            make_config(tmp_path),
            "translate",
            str(book),
            "--out",
            str(tmp_path / "out.epub"),
            "--model",
            TUNED,
            "--ctx",
            "6000",
            "--parallel",
            "1",
            "--no-tm",
        ]
    )

    assert code == 0
    record = json.loads((logs / RUN).read_text(encoding="utf-8"))
    assert (record["serving"]["ctx"], record["serving"]["parallel"]) == (6000, 1)
    assert record["serving"]["kv_type"] == "f16", "флаг не сбрасывает остальной профиль"


def test_check_and_models_show_the_tuned_keys(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_live_server", lambda cfg: {"state": "down", "alias": "", "file": ""})
    config = make_config(tmp_path, model=TUNED, glossary_model=TUNED)

    assert main(["--config", config, "models"]) == 0
    printed = capsys.readouterr().out
    tuned_line = next(line for line in printed.splitlines() if TUNED in line)
    assert "draft_n_max: 6" in tuned_line, tuned_line
    assert "kv_type: f16" in tuned_line and "flash_attn: off" in tuned_line, tuned_line
    assert "load_mode: mmap" in tuned_line and "extra_args: --no-mmap" in tuned_line, tuned_line
    # Дефолты на каждом профиле — шум: молча применённый ключ и есть причина
    # «я поменял конфиг, а прогоны не изменились».
    quiet_line = next(line for line in printed.splitlines() if BIG in line)
    assert "kv_type" not in quiet_line and "сервер —" not in quiet_line, quiet_line

    assert main(["--config", config, "check"]) == 0
    checked = capsys.readouterr().out
    assert "draft_n_max: 6" in checked, checked


def test_check_fails_loudly_on_an_unsupported_profile_key(tmp_path, monkeypatch, capsys):
    # Профиль читают руками; молча проигнорированный ключ означает прогон со
    # старыми аргументами, поэтому ошибка — до поднятия сервера.
    path = tmp_path / "config.yaml"
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(GGUF_STUB)
    path.write_text(
        f"model: m\nglossary_model: m\nmodels:\n  m:\n    file: {gguf.as_posix()}\n    top_k: 5\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "_live_server", lambda cfg: {"state": "down", "alias": "", "file": ""})

    assert main(["--config", str(path), "check"]) == 1
    err = capsys.readouterr().err
    assert "models.m" in err and "top_k" in err, err
    assert "Traceback" not in err, "неверный конфиг — сообщение, а не падение"


class _MemoryReplyClient:
    """Клиент, отвечающий готовой Book Memory: анализатору хватает одной реплики."""

    model = BIG

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def chat(self, system, user, json_format=False, max_tokens=None):
        self.calls.append(
            {"json_format": json_format, "max_tokens": max_tokens}
        )
        from translator.llm.client import ChatResult

        return ChatResult(
            text=json.dumps(
                {
                    "characters": [{"name": "Ann", "translation": "Энн"}],
                    "terms": [{"original": "Bomb Light", "translation": "Свет бомбы"}],
                    "style": ["Dry."],
                    "dialogue": ["Dashes."],
                    "chapter_summaries": ["Start."],
                }
            ),
            seconds=0.1,
        )


def _memory_stub(monkeypatch, specs):
    client = _MemoryReplyClient()

    def fake_connect(spec, manager=None, **kwargs):
        specs.append(spec)
        return client

    monkeypatch.setattr(cli, "connect", fake_connect)
    monkeypatch.setattr(cli, "get_manager", lambda **kwargs: _SilentManager())
    return client


def test_memory_sizes_window_from_material_not_a_ceiling(tmp_path, monkeypatch, capsys):
    """Окно слота для анализатора считается из фактической выжимки: профиль с
    окном 8192 остаётся при 8192, а не раздувается до константы 16384."""
    specs: list = []
    client = _memory_stub(monkeypatch, specs)
    book = tmp_path / "book.epub"
    write_book(book, ["Hello world.", "Second block."])
    out = tmp_path / "memory.yaml"

    assert main(["--config", make_config(tmp_path), "memory", str(book), "--out", str(out)]) == 0
    assert specs[0].ctx == 8192, "профильное окно не расширяется без нужды"
    assert specs[0].parallel == 1, "выжимка — один запрос, слоты не плодятся"
    assert "Внимание: окно сервера" not in capsys.readouterr().out
    # Предел генерации — от числа глав, не от размера промпта: пара «выжимка +
    # ответ» обязана влезть в окно (иначе JSON резался по краю контекста).
    from translator.memory.analyzer import analyzer_output_budget

    assert client.calls[0]["max_tokens"] == analyzer_output_budget(1)


def test_memory_warns_when_window_exceeds_profile(tmp_path, monkeypatch, capsys):
    """Профиль без ctx наследует глобальные 1024: выжимке этого мало, окно
    поднимается — и подъем обязан быть видимым, потому что профиль мерил пик
    VRAM при своём окне."""
    specs: list = []
    _memory_stub(monkeypatch, specs)
    book = tmp_path / "book.epub"
    write_book(book, ["Hello world.", "Second block."])
    out = tmp_path / "memory.yaml"

    config = make_config(tmp_path, model=BARE, glossary_model=BARE)
    assert main(["--config", config, "memory", str(book), "--out", str(out)]) == 0

    from translator.documents.epub import EpubDocument
    from translator.memory.analyzer import (
        MATERIAL_BUDGET,
        analyzer_num_ctx,
        build_material,
    )

    material = build_material(EpubDocument(book).chapters, MATERIAL_BUDGET)
    expected = max(1024, analyzer_num_ctx(material, 1))
    assert specs[0].ctx == expected, "окно считается из выжимки, а не с потолка"
    printed = capsys.readouterr().out
    assert f"окно сервера {expected} токенов" in printed
    assert "2048" in printed, "в предупреждении видно профильное окно"
