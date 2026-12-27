from __future__ import annotations

import pytest

# Тонкий слой студии существует только с extra `studio`; ядро пайплайна проверяется
# и без него, поэтому отсутствующий fastapi — это пропуск, а не ошибка.
pytest.importorskip("fastapi", reason="studio extras не установлены")

from translator.config import Config  # noqa: E402
from translator.llm.client import LlamaError  # noqa: E402
from translator.studio import server  # noqa: E402

def _props(tmp_path, **overrides) -> dict:
    """Ответ живого llama.cpp b12974: алиас, GGUF в прямых слэшах, слоты, ctx на слот."""
    props = {
        "model_alias": "big",
        "model_path": (tmp_path / "big.gguf").as_posix(),
        "total_slots": 5,
        "default_generation_settings": {"n_ctx": 8192},
        "build_info": "b12974-72a780e6a",
        "model_ftype": "Q4_K_M",
    }
    props.update(overrides)
    return props


def _config(tmp_path) -> Config:
    binary = tmp_path / "llama-server.exe"
    binary.write_bytes(b"MZ")
    gguf = tmp_path / "big.gguf"
    gguf.write_bytes(b"GGUF")
    return Config(
        llama_bin=str(binary),
        model="big",
        glossary_model="big",
        models={"big": {"file": str(gguf), "ctx": 4096, "parallel": 3}},
    )


def _stub_port(monkeypatch, *, health: str, props, manager_state: dict) -> None:
    class FakeClient:
        def __init__(self, base_url: str, **kwargs):
            self.base_url = base_url

        def health(self) -> str:
            return health

        def props(self) -> dict:
            if isinstance(props, Exception):
                raise props
            return props

    monkeypatch.setattr(server, "LlamaClient", FakeClient)
    monkeypatch.setattr(server.jobs, "server_status", lambda: dict(manager_state))


def test_an_idle_port_is_the_normal_state(tmp_path, monkeypatch):
    _stub_port(monkeypatch, health="down", props={}, manager_state={"running": False})

    state = server._llama_state(_config(tmp_path))

    assert state["running"] is False and state["owned"] is False
    assert state["adoptable"] is False and state["error"] == ""


def test_a_foreign_server_that_fits_the_profile_is_marked_adoptable(tmp_path, monkeypatch):
    """Пугать остановкой там, где задача просто заработает, — хуже молчания.

    Экран «Модели» обязан различать занятый порт-вахту и порт с чужой моделью:
    первый перевод подхватит, второй — потребует llama-stop.
    """
    _stub_port(monkeypatch, health="ok", props=_props(tmp_path), manager_state={"running": False})

    state = server._llama_state(_config(tmp_path))

    assert state["running"] is True and state["owned"] is False
    assert state["adoptable"] is True, "чужой процесс годится профилю перевода"
    assert state["alias"] == "big" and state["slots"] == 5
    assert state["quantization"] == "Q4_K_M"


def test_a_foreign_server_of_another_model_is_not_adoptable(tmp_path, monkeypatch):
    _stub_port(
        monkeypatch,
        health="ok",
        props=_props(tmp_path, model_alias="other"),
        manager_state={"running": False},
    )

    state = server._llama_state(_config(tmp_path))

    assert state["running"] is True and state["adoptable"] is False


def test_a_server_too_small_for_the_profile_is_not_adoptable(tmp_path, monkeypatch):
    _stub_port(
        monkeypatch,
        health="ok",
        props=_props(tmp_path, total_slots=1),
        manager_state={"running": False},
    )

    assert server._llama_state(_config(tmp_path))["adoptable"] is False


def test_the_studios_own_server_is_never_foreign(tmp_path, monkeypatch):
    _stub_port(
        monkeypatch,
        health="ok",
        props=_props(tmp_path),
        manager_state={"running": True, "adopted": False, "uptime": 12},
    )

    state = server._llama_state(_config(tmp_path))

    assert state["owned"] is True and state["adoptable"] is False
    assert state["uptime"] == 12, "аптайм своего процесса знает студия"


def test_an_adopted_server_is_not_reported_as_owned(tmp_path, monkeypatch):
    """Подхваченный процесс студии не принадлежит: кнопка «остановить» на нём врёт."""
    _stub_port(
        monkeypatch,
        health="ok",
        props=_props(tmp_path),
        manager_state={"running": True, "adopted": True, "alias": "big", "uptime": 30},
    )

    state = server._llama_state(_config(tmp_path))

    assert state["owned"] is False and state["adoptable"] is True
    assert state["uptime"] is None, "аптайм чужого процесса менеджер не измеряет"


def test_a_loading_server_has_nothing_to_compare(tmp_path, monkeypatch):
    """Пока GGUF грузится, `/props` отвечает ошибкой: обещать подхват рано."""
    _stub_port(
        monkeypatch,
        health="loading",
        props=LlamaError("503"),
        manager_state={"running": False},
    )

    state = server._llama_state(_config(tmp_path))

    assert state["loading"] is True and state["ready"] is False
    assert state["adoptable"] is False and state["quantization"] is None


def test_a_profile_gone_from_the_config_does_not_break_the_page(tmp_path, monkeypatch):
    """`model` указывает в несуществующий профиль: интерфейс молча теряет подхват."""
    cfg = _config(tmp_path)
    cfg.model = "ghost"
    _stub_port(monkeypatch, health="ok", props=_props(tmp_path), manager_state={"running": False})

    state = server._llama_state(cfg)

    assert state["adoptable"] is False and state["running"] is True
