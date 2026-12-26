from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .server import LlamaError, ServerManager, ServerSpec, _probe_health, get_manager


@dataclass
class ChatResult:
    text: str
    seconds: float
    prompt_tokens: int = 0
    eval_tokens: int = 0

    @property
    def tokens_per_second(self) -> float:
        return self.eval_tokens / self.seconds if self.seconds > 0 else 0.0


# Замер проекта (комментарий в configs/default.yaml): чанк ~2100 знаков ≈ 620
# токенов. Оценка занижает число знаков на токен — для предела это безопасная
# сторона: лишний запас стоит немного, обрезанный ответ стоит добивки.
CHARS_PER_TOKEN = 3


def estimate_tokens(text: str) -> int:
    """Токены по символам: точный счётчик знает только сервер со своим вокабом."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def completion_budget(prompt_tokens: int) -> int:
    """Предел генерации одного запроса: перевод не длиннее входа с запасом,
    нижняя планка — на мелкие запросы и рассуждения думающих моделей."""
    return max(1024, prompt_tokens * 2 + 256)


def _token_count(value: object) -> int:
    """Счётчик токенов — только статистика: битое значение не портит ответ."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class LlamaClient:
    """Клиент OpenAI-совместимого API llama-server. Потокобезопасен: общего состояния нет."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081",
        model: str = "translategemma-27b",
        temperature: float = 0.2,
        timeout: float = 900.0,
        think: bool | None = None,
        context_limit: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.think = think
        # Окно одного слота: сервер получает ctx × parallel, слот делит его поровну.
        # Раннер по нему подгоняет размер чанка под полный запрос с ответом.
        self.context_limit = context_limit

    def _request(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data else {}
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise LlamaError(f"llama-server вернул HTTP {exc.code} для {path}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LlamaError(f"llama-server недоступен по адресу {self.base_url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LlamaError(f"llama-server вернул не JSON для {path}") from exc
        if not isinstance(body, dict):
            # Прокси или заглушка могут отдать null либо список: нить, бегущая по
            # чанкам, понимает только LlamaError — остальное убило бы весь прогон.
            raise LlamaError(f"llama-server вернул не объект JSON для {path}")
        return body

    def health(self) -> str:
        return _probe_health(self.base_url)

    def props(self) -> dict:
        return self._request("/props", timeout=15)

    def models(self) -> list[str]:
        data = self._request("/v1/models", timeout=15)
        entries = data.get("data") or []
        # Пустой id — запись без имени: в списке моделей она только мешает.
        ids = [str(entry.get("id") or "") for entry in entries if isinstance(entry, dict)]
        return sorted({name for name in ids if name})

    def has_model(self, name: str | None = None) -> bool:
        """Загружена ли модель: сервер держит один профиль, сверяем его алиас."""
        name = name or self.model
        try:
            props = self.props()
        except LlamaError:
            return False
        loaded = str(props.get("model_alias") or props.get("model_path") or "")
        return name == loaded or name in self.models()

    def chat(
        self,
        system: str,
        user: str,
        json_format: bool = False,
        max_tokens: int | None = None,
    ) -> ChatResult:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }
        if self.think is False:
            # Хватает одного ключа: на llama.cpp b12974 gemma4-31b даёт 127 токенов и
            # пустое `reasoning_content` и с `chat_template_kwargs`, и без него. Чужой
            # шаблон (TranslateGemma) на `enable_thinking` отвечает 400, поэтому его нет.
            payload["reasoning_effort"] = "none"
        if json_format:
            payload["response_format"] = {"type": "json_object"}
        # Предел генерации от размера запроса: без него зациклившаяся модель
        # жгла бы минуты до конца контекста, а лимит виден в finish_reason.
        # Явный предел задают вызовы, чей ответ не пропорционален промпту
        # (анализатор книги): их план генерации считает вызывающий.
        prompt_tokens = estimate_tokens(system) + estimate_tokens(user)
        payload["max_tokens"] = max_tokens if max_tokens else completion_budget(prompt_tokens)
        started = time.perf_counter()
        data = self._request("/v1/chat/completions", payload)
        elapsed = time.perf_counter() - started
        choices = data.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        finish = choice.get("finish_reason") if isinstance(choice, dict) else None
        if isinstance(finish, str) and finish.casefold() == "length":
            # Обрезанный ответ неотличим от законченного по самому тексту:
            # недопереведённый хвост уехал бы в книгу как перевод. Ответа нет.
            raise LlamaError(
                "модель обрезала ответ (finish_reason=length): ответ неполный"
            )
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            # Сломанная форма ответа (choices=[null], message строкой, content
            # объектом) — это «ответа нет», а не текст: пустая строка уводит чанк
            # в добивку, как и остальные битые ответы. Словарь, прошедший бы в
            # text, уронил бы нить раннера на первом .strip().
            content = ""
        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        return ChatResult(
            text=content,
            seconds=elapsed,
            prompt_tokens=_token_count(usage.get("prompt_tokens")),
            eval_tokens=_token_count(usage.get("completion_tokens")),
        )


def connect(
    spec: ServerSpec,
    manager: ServerManager | None = None,
    *,
    temperature: float = 0.2,
    timeout: float = 900.0,
    think: bool | None = None,
) -> LlamaClient:
    """Поднять сервер под профиль (или переиспользовать живой) и вернуть клиент."""
    handle = (manager or get_manager()).ensure(spec)
    return LlamaClient(
        base_url=handle.spec.url,
        model=handle.spec.alias,
        temperature=temperature,
        timeout=timeout,
        think=think,
        context_limit=spec.ctx,
    )
