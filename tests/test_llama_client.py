from __future__ import annotations

import copy
import io
import json
import os
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from translator.config import (
    Config,
    load_config,
    model_profile,
    note_adoption,
    resolve_profile,
    server_spec,
    serving_record,
)
from translator.llm import client as client_module
from translator.llm.client import (
    ChatResult,
    LlamaClient,
    completion_budget,
    connect,
    estimate_tokens,
)
from translator.llm.server import LlamaError, ServerSpec

BASE_URL = "http://127.0.0.1:8081"
ALIAS = "translategemma-27b"
REFUSED = urllib.error.URLError(ConnectionRefusedError(10061, "отказ в подключении"))


class FakeResponse:
    def __init__(self, body: bytes):
        self.body = body
        self.closed = False

    def read(self) -> bytes:
        return self.body

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def http_error(url: str, code: int, body: bytes = b'{"error":{"code":500,"message":"boom"}}') -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "server error", {}, io.BytesIO(body))


class HttpStub:
    """urllib.request.urlopen на замену: помнит запросы и отвечает по пути URL.

    Ответ расходуется по одному, последний остаётся действующим. Путь без скрипта —
    ошибка теста, а не запрос в сеть: офлайн-детерминизм важнее удобства.
    """

    def __init__(self, routes: dict[str, list] | None = None, default=REFUSED):
        self.routes = {path: list(items) for path, items in (routes or {}).items()}
        self.default = default
        self.requests: list[SimpleNamespace] = []

    def __call__(self, request, timeout=None):
        url = getattr(request, "full_url", str(request))
        path = urlsplit(url).path
        raw = getattr(request, "data", None)
        headers = {key.lower(): value for key, value in getattr(request, "headers", {}).items()}
        self.requests.append(
            SimpleNamespace(
                url=url,
                path=path,
                payload=json.loads(raw.decode("utf-8")) if raw else None,
                headers=headers,
                timeout=timeout,
            )
        )
        script = self.routes.get(path)
        if script:
            item = script.pop(0) if len(script) > 1 else script[0]
        elif self.default is not None:
            item = self.default
        else:
            raise AssertionError(f"нет ответа на {path}; запланированы {sorted(self.routes)}")
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, int):
            raise http_error(url, item)
        if isinstance(item, FakeResponse):
            return item
        body = item if isinstance(item, bytes) else json.dumps(item, ensure_ascii=False).encode("utf-8")
        return FakeResponse(body)

    @property
    def paths(self) -> list[str]:
        return [request.path for request in self.requests]

    def payload(self, index: int = 0) -> dict:
        return self.requests[index].payload


class FakeTime:
    """perf_counter с фиксированным шагом: длительность запроса предсказуема в тестах."""

    def __init__(self, step: float = 2.0):
        self.step = step
        self.now = 0.0

    def perf_counter(self) -> float:
        value = self.now
        self.now += self.step
        return value


def completion(content="[[1]] Привет, мир", **fields) -> dict:
    data = {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 400},
    }
    data.update(fields)
    return data


def make_client(monkeypatch, routes: dict[str, list] | None = None, default=REFUSED, **kwargs) -> tuple[LlamaClient, HttpStub]:
    monkeypatch.setattr(client_module, "time", FakeTime(step=kwargs.pop("seconds", 2.0)))
    http = HttpStub(routes, default=default)
    monkeypatch.setattr(urllib.request, "urlopen", http)
    kwargs.setdefault("base_url", BASE_URL)
    kwargs.setdefault("model", ALIAS)
    return LlamaClient(**kwargs), http


# --- формат запроса -----------------------------------------------------------


def test_chat_posts_system_then_user_to_the_openai_endpoint(monkeypatch):
    client, http = make_client(monkeypatch, {"/v1/chat/completions": [completion()]}, temperature=0.3, timeout=123.0)

    client.chat("СИСТЕМНЫЙ ПРОМПТ", "[[1]] Hello")

    assert http.paths == ["/v1/chat/completions"]
    assert http.requests[0].url == f"{BASE_URL}/v1/chat/completions"
    assert http.requests[0].timeout == 123.0, "cfg.timeout обязан доходить до urllib: глава переводится минутами"
    assert http.requests[0].headers.get("content-type") == "application/json"
    payload = http.payload()
    assert payload["model"] == ALIAS, "сервер знает только одну модель — её алиас из --alias"
    assert payload["stream"] is False, "стриминг ломает разбор [[n]]: ответ парсится целиком"
    assert payload["temperature"] == 0.3
    assert payload["messages"] == [
        {"role": "system", "content": "СИСТЕМНЫЙ ПРОМПТ"},
        {"role": "user", "content": "[[1]] Hello"},
    ]


def test_base_url_trailing_slash_does_not_break_the_path(monkeypatch):
    client, http = make_client(monkeypatch, {"/v1/chat/completions": [completion()]}, base_url=f"{BASE_URL}/")
    client.chat("s", "u")
    assert http.requests[0].url == f"{BASE_URL}/v1/chat/completions"


def test_json_format_is_requested_only_when_asked(monkeypatch):
    client, http = make_client(monkeypatch, {"/v1/chat/completions": [completion()]})

    client.chat("s", "u")
    assert "response_format" not in http.payload(0)

    client.chat("s", "u", json_format=True)
    assert http.payload(1)["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    "think, disabled",
    [(False, True), (True, False), (None, False)],
)
def test_no_think_switches_the_one_knob_that_every_template_understands(monkeypatch, think, disabled):
    # На живой 31B это 127 токенов вместо 665. `chat_template_kwargs` сюда не входит
    # намеренно: TranslateGemma-шаблон переменной enable_thinking не объявляет, и
    # llama.cpp b12974 отвечает 400 на незнакомый ключ — падал бы весь прогон.
    client, http = make_client(monkeypatch, {"/v1/chat/completions": [completion()]}, think=think)
    client.chat("s", "u")
    payload = http.payload()
    if disabled:
        assert payload["reasoning_effort"] == "none"
    else:
        assert "reasoning_effort" not in payload
    assert "chat_template_kwargs" not in payload


# --- разбор ответа ------------------------------------------------------------


def test_chat_maps_text_tokens_and_speed(monkeypatch):
    body = completion("[[1]] Привет\n[[2]] мир", usage={"prompt_tokens": 1500, "completion_tokens": 300})
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [body]}, seconds=4.0)

    result = client.chat("s", "u")

    assert isinstance(result, ChatResult)
    assert result.text == "[[1]] Привет\n[[2]] мир", "маркеры чанка обязан приходить целым"
    assert result.prompt_tokens == 1500
    assert result.eval_tokens == 300
    assert result.seconds == pytest.approx(4.0)
    assert result.tokens_per_second == pytest.approx(75.0)


def test_markers_survive_the_round_trip_untouched(monkeypatch):
    text = "\n".join(f"[[{index}]] Перевод блока {index}" for index in range(1, 25))
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [completion(text)]})
    assert client.chat("s", "u").text == text


def test_reasoning_never_leaks_into_text(monkeypatch):
    # Пайплайн вытаскивает [[n]] из .text: рассуждения внутри ломают каждый чанк
    # и гонят прогон через fallback по одному сегменту.
    body = completion(
        "[[1]] Привет",
        choices=[
            {
                "message": {
                    "content": "[[1]] Привет",
                    "reasoning": "РАЗМЫШЛЕНИЕ_О ПЕРЕВОДЕ",
                    "reasoning_content": "СОЖЖЕНИЕ_ВРЕМЕНИ",
                }
            }
        ],
    )
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [body]})

    text = client.chat("s", "u").text

    assert text == "[[1]] Привет"
    assert "РАЗМЫШЛЕНИЕ" not in text
    assert "СОЖЖЕНИЕ" not in text


@pytest.mark.parametrize(
    "body",
    [
        {"choices": []},
        {},
        {"choices": [{}]},
        {"choices": [{"message": None}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [None]},
        {"choices": ["текст вместо объекта"]},
        {"choices": {"0": {"message": {"content": "привет"}}}},
        {"choices": [{"message": "строкой"}]},
        {"choices": [{"message": {"content": {"partials": []}}}]},
        {"choices": [{"message": {"content": ["часть текста"]}}]},
    ],
)
def test_broken_answer_yields_empty_text_instead_of_crashing(monkeypatch, body):
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [body]})
    result = client.chat("s", "u")
    assert result.text == ""
    assert (result.prompt_tokens, result.eval_tokens) == (0, 0)


def test_broken_usage_keeps_the_text_and_drops_the_counters(monkeypatch):
    """usage списком или со словами вместо чисел — статистика, а не ответ: текст проходит."""
    client, _ = make_client(
        monkeypatch,
        {"/v1/chat/completions": [completion("[[1]] Привет", usage=["мусор"])]},
    )
    result = client.chat("s", "u")
    assert result.text == "[[1]] Привет"
    assert (result.prompt_tokens, result.eval_tokens) == (0, 0)


def test_non_numeric_token_counts_are_zero(monkeypatch):
    body = completion(
        "[[1]] Привет",
        usage={"prompt_tokens": "много", "completion_tokens": None},
    )
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [body]})
    result = client.chat("s", "u")
    assert result.text == "[[1]] Привет"
    assert (result.prompt_tokens, result.eval_tokens) == (0, 0)


def test_tokens_per_second_survives_a_zero_duration():
    assert ChatResult(text="x", seconds=0.0, eval_tokens=50).tokens_per_second == 0.0


# --- бюджет генерации и обрыв -------------------------------------------------


def test_chat_sets_a_generation_budget_scaled_to_the_prompt(monkeypatch):
    # Без max_tokens зациклившаяся модель жгла минуты до конца контекста.
    client, http = make_client(monkeypatch, {"/v1/chat/completions": [completion()]})
    client.chat("СИСТЕМНЫЙ ПРОМПТ", "[[1]] Hello")

    expected = completion_budget(
        estimate_tokens("СИСТЕМНЫЙ ПРОМПТ") + estimate_tokens("[[1]] Hello")
    )
    assert http.payload()["max_tokens"] == expected
    assert expected >= 1024, "нижняя планка — на мелкие запросы и рассуждения"


@pytest.mark.parametrize("finish", ["length", "Length", "LENGTH"])
def test_truncated_answer_is_an_error_not_a_translation(monkeypatch, finish):
    """Обрыв по лимиту неотличим от законченного ответа по тексту: принятый
    недоперевод уехал бы в книгу. Ответ «обрезан» — значит ответа нет."""
    body = completion("[[1]] Привет, м")
    body["choices"][0]["finish_reason"] = finish
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [body]})
    with pytest.raises(LlamaError) as excinfo:
        client.chat("s", "u")
    assert "finish_reason=length" in str(excinfo.value)
    assert "обрез" in str(excinfo.value)


@pytest.mark.parametrize("finish", ["stop", "tool_calls", None])
def test_finish_reasons_other_than_length_keep_the_answer(monkeypatch, finish):
    body = completion("[[1]] Привет")
    if finish is not None:
        body["choices"][0]["finish_reason"] = finish
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [body]})
    assert client.chat("s", "u").text == "[[1]] Привет"


# --- ошибки -------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply, marker",
    [
        (500, "500"),
        (400, "400"),
        (503, "503"),
        (REFUSED, "127.0.0.1"),
        (TimeoutError(), "127.0.0.1"),
        (b"<html>not json</html>", "JSON"),
    ],
)
def test_failures_become_readable_llama_errors(monkeypatch, reply, marker):
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [reply]})
    with pytest.raises(LlamaError) as excinfo:
        client.chat("s", "u")

    message = str(excinfo.value)
    assert marker in message
    assert message.strip() and "\n" not in message.strip(), "сообщение обязано быть в одну строку"
    assert any(char in message for char in "абвгдежзийклмнопрстуфхцчшщъыьэюя"), "объяснение — по-русски"
    assert "Traceback" not in message
    assert excinfo.value.__cause__ is not None, "истинную причину сохраняем в цепочке, но не в тексте"


@pytest.mark.parametrize("body", [b"null", b"[]", b'"done"', b"13"])
def test_json_that_is_not_an_object_is_an_error(monkeypatch, body):
    """Нить по чанкам понимает только LlamaError: заглушка с `null` не роняет весь прогон."""
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [body]})
    with pytest.raises(LlamaError) as excinfo:
        client.chat("s", "u")

    message = str(excinfo.value)
    assert "не объект JSON" in message
    assert message.strip() and "\n" not in message.strip()


def test_http_error_body_is_truncated(monkeypatch):
    reply = http_error(f"{BASE_URL}/v1/chat/completions", 500, b"x" * 4000)
    client, _ = make_client(monkeypatch, {"/v1/chat/completions": [reply]})
    with pytest.raises(LlamaError) as excinfo:
        client.chat("s", "u")
    assert len(str(excinfo.value)) < 700, "тело ошибки не должно забивать журнал студии"


def test_error_message_names_the_endpoint(monkeypatch):
    client, _ = make_client(monkeypatch, {"/props": [500]})
    with pytest.raises(LlamaError) as excinfo:
        client.props()
    assert "/props" in str(excinfo.value)


# --- служебные вызовы ---------------------------------------------------------


def test_props_and_models_use_the_short_budget(monkeypatch):
    client, http = make_client(
        monkeypatch,
        {"/props": [{"total_slots": 3}], "/v1/models": [{"data": [{"id": "b"}, {"id": "a"}, "мусор"]}]},
        timeout=900.0,
    )

    assert client.props() == {"total_slots": 3}
    assert client.models() == ["a", "b"]

    assert http.paths == ["/props", "/v1/models"]
    assert [request.timeout for request in http.requests] == [15, 15], (
        "проверка модели не имеет права ждать девять минут"
    )


def test_models_skips_entries_without_an_id(monkeypatch):
    client, _ = make_client(monkeypatch, {"/v1/models": [{"data": [{"id": "x"}, None, {"other": 1}]}]})
    assert client.models() == ["x"]


def test_models_survives_a_null_data_field(monkeypatch):
    client, _ = make_client(monkeypatch, {"/v1/models": [{"data": None}]})
    assert client.models() == []


@pytest.mark.parametrize(
    "body, expected",
    [
        (FakeResponse(b'{"status": "ok"}'), "ok"),
        (503, "loading"),
        (REFUSED, "down"),
    ],
)
def test_health_probes_the_health_endpoint_of_the_base_url(monkeypatch, body, expected):
    client, http = make_client(monkeypatch, {"/health": [body]})
    assert client.health() == expected
    assert http.requests[0].url == f"{BASE_URL}/health"


def test_has_model_trusts_the_model_alias_key(monkeypatch):
    # В сборке b12974 /props отдаёт model_alias; model_path_alias там нет.
    client, http = make_client(monkeypatch, {"/props": [{"model_alias": ALIAS}]})
    assert client.has_model() is True
    assert http.paths == ["/props"], "совпал алиас — список моделей запрашивать не нужно"


def test_has_model_falls_back_to_the_models_list(monkeypatch):
    client, http = make_client(
        monkeypatch,
        {"/props": [{"model_path": "F:/llama/models/other.gguf"}], "/v1/models": [{"data": [{"id": ALIAS}]}]},
    )
    assert client.has_model(ALIAS) is True
    assert http.paths == ["/props", "/v1/models"]


def test_has_model_is_false_for_another_loaded_model(monkeypatch):
    client, _ = make_client(
        monkeypatch,
        {"/props": [{"model_alias": "gemma4-31b"}], "/v1/models": [{"data": [{"id": "gemma4-31b"}]}]},
    )
    assert client.has_model(ALIAS) is False


def test_has_model_is_false_when_the_server_does_not_answer(monkeypatch):
    client, http = make_client(monkeypatch, {"/props": [REFUSED]})
    assert client.has_model() is False
    assert http.paths == ["/props"], "упавший /props не превращаем в серию запросов"


# --- connect ------------------------------------------------------------------


class StubManager:
    def __init__(self):
        self.specs: list[ServerSpec] = []

    def ensure(self, spec: ServerSpec):
        self.specs.append(spec)
        return SimpleNamespace(spec=spec)


def test_connect_binds_the_client_to_the_live_handle():
    spec = ServerSpec(binary="b", file="f", alias="gemma4-31b", port=9191, ctx=8192, parallel=1)
    manager = StubManager()
    client = connect(spec, manager, temperature=0.7, timeout=42.0, think=False)

    assert manager.specs == [spec]
    assert client.base_url == "http://127.0.0.1:9191"
    assert client.model == "gemma4-31b"
    assert client.temperature == 0.7
    assert client.timeout == 42.0
    assert client.think is False
    assert client.context_limit == 8192, (
        "-c — общий контекст сервера, слот получает свою долю: это окно одного запроса"
    )


def test_connect_uses_the_singleton_manager_by_default(monkeypatch):
    manager = StubManager()
    monkeypatch.setattr(client_module, "get_manager", lambda: manager)
    connect(ServerSpec(binary="b", file="f", alias=ALIAS))
    assert len(manager.specs) == 1


# --- параллельность -----------------------------------------------------------


def test_client_is_safe_for_chunks_in_flight(monkeypatch):
    # Инвариант 16: пул нитей держит parallel чанков на одном клиенте.
    workers = 4
    gate = threading.Barrier(workers)
    seen: list[dict] = []
    guard = threading.Lock()

    def urlopen(request, timeout=None):
        payload = json.loads(request.data.decode("utf-8"))
        gate.wait(5.0)  # все нити обязаны оказаться в полёте одновременно
        with guard:
            seen.append(payload)
        user = payload["messages"][1]["content"]
        return FakeResponse(json.dumps(completion(f"ответ на {user}"), ensure_ascii=False).encode("utf-8"))

    monkeypatch.setattr(client_module, "time", FakeTime(step=0.5))
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    client = LlamaClient(base_url=BASE_URL, model=ALIAS)
    before = dict(vars(client))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda index: client.chat("СИСТЕМА", f"чанк {index}"), range(workers)))

    assert [result.text for result in results] == [f"ответ на чанк {index}" for index in range(workers)]
    assert len(seen) == workers
    assert {request["messages"][1]["content"] for request in seen} == {f"чанк {index}" for index in range(workers)}
    assert vars(client) == before, "клиент не должен накапливать состояние между запросами"


def test_chat_system_prompt_is_not_rewritten(monkeypatch):
    client, http = make_client(monkeypatch, {"/v1/chat/completions": [completion()]}, temperature=0.2)
    system = "Ты переводчик. Верни те же токены ⟦1⟧…⟦/1⟧ и [[n]]."
    client.chat(system, "[[1]] Hello ⟦1⟧world⟦/1⟧")
    payload = http.payload()
    assert payload["messages"][0]["content"] == system
    assert payload["messages"][1]["content"] == "[[1]] Hello ⟦1⟧world⟦/1⟧"


# --- конфиг -------------------------------------------------------------------


PROFILES = {
    "big": {"file": "models/big.gguf", "ctx": 8192, "parallel": 1},
    "small": {
        "file": "models/small.gguf",
        "draft": "models/draft.gguf",
        "template": "templates/small.jinja",
        "ctx": 4096,
        "parallel": 3,
    },
    "bare": {"file": "models/bare.gguf"},
}


def registry_config(**overrides) -> Config:
    kwargs: dict = {"models": copy.deepcopy(PROFILES), "num_ctx": 1024, "parallel": 2, "llama_port": 9099}
    kwargs.update(overrides)
    return Config(**kwargs)


def test_server_spec_prefers_explicit_arguments():
    spec = server_spec(registry_config(), "small", num_ctx=2048, parallel=5)
    assert spec.ctx == 2048
    assert spec.parallel == 5


@pytest.mark.parametrize(
    "kwargs",
    [{"num_ctx": 0}, {"num_ctx": -8192}, {"parallel": 0}, {"parallel": -3}],
)
def test_server_spec_rejects_a_non_positive_override(kwargs):
    """Явный ноль не проваливается в fallback через `or`: «--ctx 0» — опечатка,
    а не «возьми из профиля». Домен тот же, что у ключей профиля."""
    with pytest.raises(ValueError) as excinfo:
        server_spec(registry_config(), "small", **kwargs)
    assert "≥ 1" in str(excinfo.value)


def test_server_spec_rejects_a_broken_config_value():
    # Поля конфига resolve_profile не проверяет: единственная точка, где
    # значение доезжает до команды запуска — здесь. Профиль с собственным
    # ключом честно затеняет битый глобальный, поэтому проверка — на «bare».
    with pytest.raises(ValueError):
        server_spec(registry_config(num_ctx=-5), "bare")
    with pytest.raises(ValueError):
        server_spec(registry_config(parallel=0), "bare")


def test_server_spec_profile_beats_global_defaults():
    spec = server_spec(registry_config(), "small")
    as_posix = lambda path: (path or "").replace("\\", "/")  # noqa: E731
    assert spec.alias == "small"
    assert spec.ctx == 4096, "ctx профиля важнее общего num_ctx"
    assert spec.parallel == 3, "parallel профиля важнее общего cfg.parallel"
    assert spec.port == 9099
    assert spec.url == registry_config().llama_url, "клиент и менеджер обязаны смотреть на один порт"
    # Относительные пути конфига разрешаются от корня проекта; разделитель — windowsый.
    assert as_posix(spec.file).endswith("models/small.gguf")
    assert as_posix(spec.draft).endswith("models/draft.gguf")
    assert as_posix(spec.template_file).endswith("templates/small.jinja")
    assert spec.load_mode == "mlock"
    assert os.path.isabs(spec.file), "относительный путь конфига разрешается от корня проекта"


def test_server_spec_falls_back_to_global_values():
    spec = server_spec(registry_config(), "bare")
    assert spec.ctx == 1024
    assert spec.parallel == 2
    assert spec.draft is None
    assert spec.template_file is None


def test_server_spec_of_the_default_translation_profile_satisfies_parallelism():
    cfg = load_config()
    assert cfg.model in cfg.models, "модель по умолчанию обязана быть в реестре профилей"
    assert cfg.glossary_model in cfg.models

    for name in cfg.models:
        spec = server_spec(cfg, name)
        assert spec.alias == name, "имя профиля уходит в --alias и в model запроса"
        assert spec.file, f"профиль {name} без GGUF переводить не сможет"
        assert spec.parallel >= 1 and spec.ctx >= 1024
        # Три слота по 8192 в 24 ГБ не влезают: KV-память вытесняет слои на CPU.
        assert spec.ctx * max(spec.parallel, 1) <= 16384, f"профиль {name} не влезет в VRAM целиком"


def test_unknown_profile_lists_the_known_ones():
    with pytest.raises(ValueError) as excinfo:
        server_spec(registry_config(), "ghost")
    message = str(excinfo.value)
    assert "ghost" in message
    assert "big" in message and "small" in message, "в сообщении обязан быть список доступных профилей"


def test_model_profile_accepts_a_missing_registry():
    assert model_profile(Config(models={}), "любая") == {}


def test_model_profile_rejects_a_non_mapping():
    with pytest.raises(ValueError):
        model_profile(Config(models={"broken": "не словарь"}), "broken")


def test_load_config_rejects_a_leftover_ollama_key(tmp_path):
    # После миграции ollama_url больше не поле Config: молча проигнорировать его
    # значит оставить пользователя с «непонятным» сервером не на том порту.
    path = tmp_path / "config.yaml"
    path.write_text("ollama_url: http://127.0.0.1:11434\nmodel: translategemma-27b\n", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_config(path)
    message = str(excinfo.value)
    assert "ollama_url" in message
    assert str(path) in message


def test_load_config_reads_known_keys(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "llama_port: 9999\nmodels:\n  m:\n    file: models/m.gguf\n    ctx: 2048\n    parallel: 2\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.llama_port == 9999
    assert cfg.llama_url == "http://127.0.0.1:9999"
    assert cfg.model == "translategemma-27b", "не указанные поля берут дефолты"
    assert server_spec(cfg, "m").ctx == 2048


# --- схема профиля (A-30) ------------------------------------------------------
#
# Реестр правят руками, и профиль — единственное место, где настраивают сервинг.
# Молча проигнорированный ключ превращает замер в иллюзию: chrF снимают с новой
# глубиной спекуляции в YAML, а сервер стартует со старой.


def test_profile_rejects_an_unknown_key():
    with pytest.raises(ValueError) as excinfo:
        resolve_profile("tuned", {"file": "models/t.gguf", "greedy_sampling": True})
    message = str(excinfo.value)
    assert "models.tuned" in message and "greedy_sampling" in message, message
    assert "ctx" in message, "сообщение обязано перечислять поддерживаемые ключи"


def test_profile_rejects_a_spelling_of_a_supported_key():
    # num_ctx — имя поля конфига, а не профиля: принять его значит перевести с
    # молча сброшенным контекстом.
    with pytest.raises(ValueError, match="num_ctx"):
        resolve_profile("tuned", {"num_ctx": 8192})


@pytest.mark.parametrize("key", ["ctx", "parallel", "draft_n_max"])
@pytest.mark.parametrize("value", [0, -8192, 1.5, "много", True, None])
def test_profile_rejects_a_non_positive_counter(key, value):
    with pytest.raises(ValueError) as excinfo:
        resolve_profile("tuned", {key: value})
    assert key in str(excinfo.value), "в сообщении обязан быть имя ключа"


def test_profile_reads_a_number_written_as_a_string():
    assert resolve_profile("tuned", {"ctx": "8192", "parallel": "2"}) == {"ctx": 8192, "parallel": 2}


@pytest.mark.parametrize(
    "key,value",
    [
        ("load_mode", "magic"),
        ("load_mode", "MMap"),
        ("flash_attn", "yes"),
        ("gpu_layers", "sometimes"),
        ("gpu_layers", -1),
        ("think", "no"),
        ("extra_args", "--mlock"),
        ("extra_args", ["--no-mmap", 5]),
        ("vram", "много"),
        ("vram", -22.1),
        ("vram", float("nan")),
        ("vram", float("inf")),
        ("file", ""),
        ("kv_type", 8),
    ],
)
def test_profile_rejects_a_value_llama_server_would_not_take(key, value):
    with pytest.raises(ValueError) as excinfo:
        resolve_profile("tuned", {key: value})
    assert key in str(excinfo.value)


def test_profile_lists_the_allowed_values_for_an_enum():
    with pytest.raises(ValueError) as excinfo:
        resolve_profile("tuned", {"load_mode": "map"})
    message = str(excinfo.value)
    for option in ("auto", "mmap", "mlock", "dio"):
        assert option in message, "опечатку чинят по списку допустимых значений"


def test_profile_accepts_the_llama_value_domains():
    profile = resolve_profile(
        "tuned",
        {
            "load_mode": "mmap+mlock",
            "flash_attn": "auto",
            "gpu_layers": "all",
            "kv_type": "q8_0",
            "extra_args": ["--no-mmap", "--threads", "16"],
            "think": False,
            "vram": 22.1,
        },
    )
    assert profile["extra_args"] == ["--no-mmap", "--threads", "16"]
    assert profile["gpu_layers"] == "all"


def test_load_config_validates_every_profile_of_the_registry(tmp_path):
    # Запасной профиль с опечаткой живёт молча и всплывает в тот день, когда его
    # выберет doctor — поэтому проверка на загрузке, а не на выборе.
    path = tmp_path / "config.yaml"
    path.write_text(
        "model: work\nglossary_model: work\n"
        "models:\n  work:\n    file: models/work.gguf\n  spare:\n    file: models/spare.gguf\n    top_k: 5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as excinfo:
        load_config(path)
    message = str(excinfo.value)
    assert "models.spare" in message and "top_k" in message, message


def test_server_spec_reads_the_tuned_keys_out_of_the_profile():
    cfg = Config(
        models={
            "tuned": {
                "file": "models/tuned.gguf",
                "draft": "models/draft.gguf",
                "ctx": 8192,
                "parallel": 1,
                "draft_n_max": 6,
                "kv_type": "f16",
                "flash_attn": "off",
                "gpu_layers": "12",
                "load_mode": "mmap",
                "extra_args": ["--no-mmap"],
            }
        },
        num_ctx=1024,
        parallel=2,
    )
    spec = server_spec(cfg, "tuned")
    assert (spec.ctx, spec.parallel) == (8192, 1)
    assert spec.draft_n_max == 6, "глубина спекуляции из YAML обязана дойти до сервера"
    assert spec.kv_type == "f16"
    assert spec.flash_attn == "off"
    assert spec.gpu_layers == "12"
    assert spec.load_mode == "mmap"
    assert spec.extra_args == ["--no-mmap"]


def test_server_spec_without_tuned_keys_keeps_the_previous_launch():
    """Профиль только с ctx/parallel сервится ровно как до схемы ключей."""
    defaults = ServerSpec(binary="b", file="f", alias="b")
    cfg = Config(
        models={"plain": {"file": "models/plain.gguf", "ctx": 4096, "parallel": 3}},
        num_ctx=1024,
        parallel=2,
    )
    spec = server_spec(cfg, "plain")
    for field_name in ("draft_n_max", "kv_type", "flash_attn", "gpu_layers", "load_mode"):
        assert getattr(spec, field_name) == getattr(defaults, field_name), field_name
    assert spec.extra_args == []


def test_serving_record_names_files_instead_of_paths():
    """Журналы и отчёты уходят в публичный репозиторий: пути этой машины — лишние."""
    cfg = Config(
        models={
            "tuned": {
                "file": "F:/llama/models/tuned.gguf",
                "draft": "F:/llama/models/draft.gguf",
                "template": "F:/llama/templates/tuned.jinja",
                "ctx": 8192,
                "parallel": 1,
                "draft_n_max": 4,
            }
        },
    )
    record = serving_record(server_spec(cfg, "tuned"))
    assert record["draft"] == "draft.gguf"
    assert record["template"] == "tuned.jinja"
    assert record["draft_n_max"] == 4
    assert (record["ctx"], record["parallel"]) == (8192, 1)
    assert not [v for v in record.values() if isinstance(v, str) and ":" in v], record


def test_serving_record_of_a_profile_without_a_draft(tmp_path):
    record = serving_record(server_spec(Config(models={"bare": {"file": "models/bare.gguf"}}), "bare"))
    assert record["draft"] is None
    assert record["draft_n_max"] is None, "глубина без черновика — ложная деталь замера"
    assert record["template"] is None


def test_note_adoption_marks_a_server_started_elsewhere():
    """Живая ёмкость рядом с профилем: иначе chrF подписан командой, которой не было."""
    record = {"ctx": 4096, "parallel": 3, "kv_type": "q8_0"}
    status = {
        "adopted": True,
        "alias": "translategemma-27b",
        "build": "b12974-72a780e6a",
        "ctx": 8192,
        "parallel": 5,
    }

    marked = note_adoption(record, status)

    assert marked["ctx"] == 4096, "профиль в журнале остаётся профилем"
    assert marked["adopted"] == {
        "alias": "translategemma-27b",
        "build": "b12974-72a780e6a",
        "ctx": 8192,
        "slots": 5,
    }


def test_note_adoption_leaves_a_self_started_run_untouched():
    record = {"ctx": 4096, "parallel": 3}
    assert note_adoption(record, {"running": True, "adopted": False}) == record
    assert note_adoption(record, {"running": False}) == record, "пустой статус — не подхват"
