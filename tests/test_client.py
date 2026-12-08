from __future__ import annotations

import io
import json
import urllib.error

import pytest

from translator.llm import client as client_module
from translator.llm.client import LlamaClient, LlamaError


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def stub(monkeypatch, body: dict):
    """Ответ llama-server без сети: возвращаем JSON и запоминаем отправленный запрос."""
    sent: list = []

    def fake_urlopen(request, timeout=None):
        sent.append(request)
        return FakeResponse(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(client_module.urllib.request, "urlopen", fake_urlopen)
    return sent


def chat_body() -> dict:
    return {
        "choices": [{"message": {"content": "перевод"}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }


def sent_payload(client, monkeypatch) -> dict:
    captured: dict = {}

    def fake_request(path, payload=None, timeout=None):
        captured["path"] = path
        captured["payload"] = payload
        return chat_body()

    monkeypatch.setattr(client, "_request", fake_request)
    client.chat("система", "пользователь")
    return captured["payload"]


def test_think_false_disables_reasoning_in_request(monkeypatch):
    payload = sent_payload(LlamaClient(think=False), monkeypatch)
    assert payload["reasoning_effort"] == "none"
    # `chat_template_kwargs` не шлём: на llama.cpp б12974 ключ unknown не ошибка, но и
    # рассуждения глушит `reasoning_effort` — второй ключ лишь плодит варианты поведения.
    assert "chat_template_kwargs" not in payload


def test_think_omitted_when_not_disabled(monkeypatch):
    for value in (True, None):
        payload = sent_payload(LlamaClient(think=value), monkeypatch)
        assert "reasoning_effort" not in payload
        assert "chat_template_kwargs" not in payload


def test_json_format_requested_for_structured_answers(monkeypatch):
    assert "response_format" not in sent_payload(LlamaClient(), monkeypatch)

    client = LlamaClient()
    captured: list = []

    def fake_request(path, payload=None, timeout=None):
        captured.append(payload)
        return chat_body()

    monkeypatch.setattr(client, "_request", fake_request)
    client.chat("с", "п", json_format=True)
    assert captured[0]["response_format"] == {"type": "json_object"}


def test_chat_posts_openai_shape_and_reads_usage(monkeypatch):
    client = LlamaClient(base_url="http://127.0.0.1:9", model="translategemma-27b")
    sent = stub(monkeypatch, chat_body())
    result = client.chat("система", "пользователь")
    assert result.text == "перевод"
    assert (result.prompt_tokens, result.eval_tokens) == (7, 3)
    assert result.tokens_per_second > 0
    body = json.loads(sent[0].data.decode("utf-8"))
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["stream"] is False
    assert body["model"] == "translategemma-27b"
    assert sent[0].full_url == "http://127.0.0.1:9/v1/chat/completions"


def test_reasoning_content_stays_out_of_text(monkeypatch):
    client = LlamaClient(base_url="http://127.0.0.1:9")
    stub(
        monkeypatch,
        {"choices": [{"message": {"content": "готово", "reasoning_content": "целая дума"}}]},
    )
    assert client.chat("с", "п").text == "готово"


def test_transport_error_reads_as_one_line(monkeypatch):
    client = LlamaClient(base_url="http://127.0.0.1:9")

    def refuse(request, timeout=None):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(client_module.urllib.request, "urlopen", refuse)
    with pytest.raises(LlamaError) as err:
        client.chat("с", "п")
    assert "недоступен" in str(err.value)


def test_http_error_keeps_status_and_body(monkeypatch):
    client = LlamaClient(base_url="http://127.0.0.1:9")

    def fail(request, timeout=None):
        raise urllib.error.HTTPError(
            "http://127.0.0.1:9/v1/chat/completions", 500, "boom", None, io.BytesIO(b"slots busy")
        )

    monkeypatch.setattr(client_module.urllib.request, "urlopen", fail)
    with pytest.raises(LlamaError) as err:
        client.chat("с", "п")
    assert "HTTP 500" in str(err.value)
    assert "slots busy" in str(err.value)


def test_has_model_matches_the_one_loaded_alias(monkeypatch):
    """Сервер держит один профиль: сверяем алиас, а не список из /v1/models."""
    client = LlamaClient(base_url="http://127.0.0.1:9", model="translategemma-27b")
    monkeypatch.setattr(client, "props", lambda: {"model_alias": "translategemma-27b"})
    monkeypatch.setattr(client, "models", lambda: ["translategemma-27b"])
    assert client.has_model() is True
    assert client.has_model("gemma4-31b") is False
    # Чужой сервер на том же порту: алиаса нет, но модель названа в /v1/models.
    monkeypatch.setattr(client, "props", lambda: {})
    monkeypatch.setattr(client, "models", lambda: ["gemma4-31b"])
    assert client.has_model("gemma4-31b") is True


def test_has_model_false_when_server_is_down(monkeypatch):
    client = LlamaClient(base_url="http://127.0.0.1:9")

    def refuse(request, timeout=None):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(client_module.urllib.request, "urlopen", refuse)
    assert client.has_model() is False


def test_non_json_answer_is_an_error_not_a_crash(monkeypatch):
    client = LlamaClient(base_url="http://127.0.0.1:9")
    monkeypatch.setattr(
        client_module.urllib.request, "urlopen", lambda request, timeout=None: FakeResponse(b"<html>")
    )
    with pytest.raises(LlamaError) as err:
        client.chat("с", "п")
    assert "не JSON" in str(err.value)
