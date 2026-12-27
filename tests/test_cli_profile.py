"""think: флаг CLI → профиль модели → молчание (инвариант 9).

Без флага `--no-think` перевод шёл с полным reasoning: на gemma4-31b это 665 токенов
и 1849 знаков рассуждений вместо 127 токенов и пустого `reasoning_content`, 20.7 с
вместо 3.9 с. Теперь `_llm_client` берёт значение из `think` профиля, а явный флаг
его перебивает — приоритет тот же, что у `ctx` и `parallel`.

`chat_template_kwargs` в запросе быть не должно ни в каком из режимов: на b12974 он
ничего не добавляет к `reasoning_effort`, а на b12723 стоил HTTP 400 на каждый запрос.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import translator.cli as cli
from translator.cli import main
from translator.config import DEFAULT_CONFIG, Config, load_config, model_profile
from translator.llm.client import LlamaClient
from translator.quality import runlog

from test_repair import write_book


class _SilentManager:
    """Менеджер-заглушка: порт свободен, подхвата нет.

    `_llm_client` после connect спрашивает `status()`, чтобы честно напечатать
    подхваченный сервер, — `object()` тут ловится AttributeError вместо теста.
    """

    def status(self) -> dict:
        return {"running": False}

QUIET = "reasoning-off"   # профиль gemma4-31b: рассуждения выключены в конфиге
LOUD = "reasoning-on"     # профиль просит рассуждения — флаг CLI обязан перебить
SILENT = "no-think-key"   # ключа нет: решает сервер, клиент ничего не подставляет


def make_config(tmp_path, **overrides) -> str:
    """Конфиг с тремя профилями, отличающимися только значением `think`."""
    shapes = {
        QUIET: {"ctx": 8192, "parallel": 1, "think": False},
        LOUD: {"ctx": 4096, "parallel": 2, "think": True},
        SILENT: {"ctx": 4096, "parallel": 3},
    }
    models = {}
    for name, profile in shapes.items():
        gguf = tmp_path / "models" / f"{name}.gguf"
        gguf.parent.mkdir(parents=True, exist_ok=True)
        gguf.write_bytes(b"gguf")
        models[name] = {"file": str(gguf), **profile}
    data = {
        "llama_bin": str(__file__),
        "llama_port": 9099,
        "model": QUIET,
        "glossary_model": QUIET,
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
def harness(monkeypatch):
    """Клиенты, которые реально вернул `_llm_client`, плюс все ушедшие payload-ы."""
    seen = SimpleNamespace(clients=[], payloads=[])

    def fake_request(self, path, payload=None, timeout=None):
        if path != "/v1/chat/completions":
            return {"model_alias": self.model, "total_n_slots": 1, "parallel": 1}
        seen.payloads.append(payload)
        user = payload["messages"][-1]["content"]
        markers = re.findall(r"^\[\[(\d+)\]\]\s*(.+)$", user, re.MULTILINE)
        text = "\n".join(f"[[{n}]] РУ:{body}" for n, body in markers) or "РУ: перевод"
        return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 9, "completion_tokens": 9}}

    def fake_connect(spec, manager=None, **kwargs):
        client = LlamaClient(base_url=spec.url, model=spec.alias, think=kwargs.get("think"))
        seen.clients.append(client)
        return client

    monkeypatch.setattr(cli, "connect", fake_connect)
    monkeypatch.setattr(cli, "get_manager", lambda **kwargs: _SilentManager())
    monkeypatch.setattr(LlamaClient, "_request", fake_request)
    return seen


@pytest.fixture
def cfg(tmp_path) -> Config:
    return load_config(Path(make_config(tmp_path)))


@pytest.fixture
def logs(tmp_path, monkeypatch):
    """Журналы прогона — в тестовый каталог, имена как у настоящих артефактов."""
    monkeypatch.setattr(runlog, "reports_dir", lambda: tmp_path)
    monkeypatch.setattr(cli, "reports_dir", lambda: tmp_path)
    return tmp_path


def translate(tmp_path, config, model, *flags) -> int:
    book = tmp_path / "book.epub"
    write_book(book, ["The one sentence is long enough to look like prose to the checks."])
    return main([
        "--config", config, "translate", str(book),
        "--out", str(tmp_path / "out.epub"), "--model", model, "--no-tm", "--no-memory", *flags,
    ])


def test_profile_think_is_used_when_the_flag_is_silent(cfg, harness):
    assert cli._llm_client(cfg, QUIET).think is False
    assert cli._llm_client(cfg, LOUD).think is True
    assert cli._llm_client(cfg, SILENT).think is None


def test_explicit_flag_beats_the_profile(cfg, harness):
    assert cli._llm_client(cfg, LOUD, think=False).think is False
    assert cli._llm_client(cfg, QUIET, think=True).think is True


def test_no_think_flag_reaches_the_request_without_template_kwargs(tmp_path, logs, harness):
    """`--no-think` на рассуждающем профиле: один ключ `reasoning_effort`, без kwargs."""
    assert translate(tmp_path, make_config(tmp_path, model=LOUD), LOUD, "--no-think") == 0
    assert harness.clients and all(c.think is False for c in harness.clients)
    assert harness.payloads, "перевод обязан был спросить модель"
    for payload in harness.payloads:
        assert payload["reasoning_effort"] == "none"
        assert "chat_template_kwargs" not in payload


def test_silent_profile_stays_out_of_the_request(tmp_path, logs, harness):
    """Профиль без `think` и флаг без значения: сервер решает сам, ключей нет."""
    assert translate(tmp_path, make_config(tmp_path, model=SILENT), SILENT) == 0
    assert all(c.think is None for c in harness.clients)
    for payload in harness.payloads:
        assert "reasoning_effort" not in payload
        assert "chat_template_kwargs" not in payload


def test_shipped_gemma4_31b_profile_is_reasoning_free():
    """Инвариант 9: `translator translate --model gemma4-31b` тоже не рассуждает."""
    cfg = load_config(DEFAULT_CONFIG)
    assert model_profile(cfg, "gemma4-31b").get("think") is False
