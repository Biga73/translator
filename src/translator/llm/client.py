from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class OllamaError(RuntimeError):
    pass


@dataclass
class ChatResult:
    text: str
    seconds: float
    prompt_tokens: int = 0
    eval_tokens: int = 0

    @property
    def tokens_per_second(self) -> float:
        return self.eval_tokens / self.seconds if self.seconds > 0 else 0.0


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "translategemma:27b",
        num_ctx: int = 8192,
        temperature: float = 0.2,
        timeout: float = 900.0,
        think: bool | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.timeout = timeout
        self.think = think

    def _request(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:500]
            raise OllamaError(f"Ollama вернула HTTP {exc.code} для {path}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaError(f"Ollama недоступна по адресу {self.base_url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama вернула не JSON для {path}") from exc

    def tags(self) -> list[dict]:
        data = self._request("/api/tags", timeout=15)
        entries = data.get("models", [])
        return entries if isinstance(entries, list) else []

    def list_models(self) -> list[str]:
        return sorted(str(entry.get("name", "")) for entry in self.tags())

    def has_model(self, name: str | None = None) -> bool:
        name = name or self.model
        models = self.list_models()
        return name in models or f"{name}:latest" in models

    def chat(self, system: str, user: str, json_format: bool = False) -> ChatResult:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        if json_format:
            payload["format"] = "json"
        started = time.perf_counter()
        data = self._request("/api/chat", payload)
        elapsed = time.perf_counter() - started
        content = (data.get("message") or {}).get("content", "")
        return ChatResult(
            text=content,
            seconds=elapsed,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            eval_tokens=int(data.get("eval_count") or 0),
        )
