from __future__ import annotations

from translator.llm.client import OllamaClient


def capture_payload(client, monkeypatch) -> dict:
    captured: dict = {}

    def fake_request(path, payload=None, timeout=None):
        captured["payload"] = payload
        return {"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1}

    monkeypatch.setattr(client, "_request", fake_request)
    client.chat("system", "user")
    return captured["payload"]


def test_think_false_is_sent(monkeypatch):
    payload = capture_payload(OllamaClient(think=False), monkeypatch)
    assert payload["think"] is False
    assert payload["options"]["num_ctx"] == 8192


def test_think_omitted_by_default(monkeypatch):
    payload = capture_payload(OllamaClient(), monkeypatch)
    assert "think" not in payload
