from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from translator.config import load_config, resolve_path, server_spec
from translator.documents.inline import (
    CHUNK_MARKER,
    MALFORMED_CLOSING,
    TOKEN_ALIASES,
    TOKEN_RE,
)
from translator.evaluation import runner
from translator.evaluation.corpus import load_testbooks
from translator.llm.client import ChatResult, LlamaError, connect
from translator.llm.server import get_manager


class GatewayError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class GatewayClient:
    def __init__(self, base_url: str, model: str, key: str, timeout: float = 900.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.key = key
        self.timeout = timeout

    def _request(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:1000]
            raise GatewayError(f"шлюз вернул HTTP {exc.code}: {body}", exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise GatewayError(f"шлюз недоступен по адресу {self.base_url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise GatewayError("шлюз вернул не JSON") from exc

    def list_models(self) -> list[str]:
        data = self._request("/v1/models", timeout=60)
        return sorted(str(item.get("id", "")) for item in data.get("data", []))

    def models(self) -> list[str]:
        return self.list_models()

    def has_model(self, name: str | None = None) -> bool:
        return (name or self.model) in self.list_models()

    def chat(self, system: str, user: str, json_format: bool = False) -> ChatResult:
        payload: dict = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_format:
            payload["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        data = self._request("/v1/chat/completions", payload)
        elapsed = time.perf_counter() - started
        try:
            choice = data["choices"][0]
            message = choice.get("message") or {}
            content = message.get("content")
            if not content:
                refusal = message.get("refusal") or choice.get("finish_reason") or "пустой ответ"
                raise GatewayError(f"модель не вернула текст: {refusal}")
            usage = data.get("usage") or {}
            result = ChatResult(
                text=content,
                seconds=elapsed,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                eval_tokens=int(usage.get("completion_tokens") or 0),
            )
            result.finish_reason = choice.get("finish_reason")
            return result
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
            raise GatewayError(f"шлюз вернул неожиданный Chat Completions: {exc}") from exc


@dataclass
class ClientStats:
    calls: int = 0
    errors: int = 0
    http_429: int = 0
    empty_responses: int = 0
    incomplete_responses: int = 0
    raw_inline_mismatches: int = 0
    raw_chunk_mismatches: int = 0
    malformed_closing_tokens: int = 0
    token_aliases: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    latency_samples: list[float] = field(default_factory=list)


class TrackedClient:
    def __init__(self, inner, label: str) -> None:
        self.inner = inner
        self.label = label
        self.stats = ClientStats()

    def models(self) -> list[str]:
        return self.inner.models()

    def has_model(self, name: str | None = None) -> bool:
        return self.inner.has_model(name)

    def chat(self, system: str, user: str, json_format: bool = False) -> ChatResult:
        self.stats.calls += 1
        try:
            result = self.inner.chat(system, user, json_format=json_format)
        except Exception as exc:
            self.stats.errors += 1
            if getattr(exc, "status", None) == 429:
                self.stats.http_429 += 1
            raise
        self.stats.seconds += result.seconds
        self.stats.latency_samples.append(result.seconds)
        self.stats.prompt_tokens += result.prompt_tokens
        self.stats.completion_tokens += result.eval_tokens
        expected_inline = [(m.group(1), int(m.group(2))) for m in TOKEN_RE.finditer(user)]
        actual_inline = [(m.group(1), int(m.group(2))) for m in TOKEN_RE.finditer(result.text)]
        if expected_inline != actual_inline:
            self.stats.raw_inline_mismatches += 1
        expected_chunks = [int(m.group(0)[2:-2]) for m in CHUNK_MARKER.finditer(user.rsplit("\n\n", 1)[-1])]
        actual_chunks = [int(m.group(0)[2:-2]) for m in CHUNK_MARKER.finditer(result.text)]
        if expected_chunks and expected_chunks != actual_chunks:
            self.stats.raw_chunk_mismatches += 1
        self.stats.malformed_closing_tokens += len(MALFORMED_CLOSING.findall(result.text))
        self.stats.token_aliases += len(TOKEN_ALIASES.findall(result.text))
        if getattr(result, "finish_reason", None) == "length":
            self.stats.incomplete_responses += 1
        return result


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def stats_dict(stats) -> dict:
    data = asdict(stats)
    issue_kinds: dict[str, int] = {}
    for issue in stats.issues:
        kind = issue.message.split(" (", 1)[0]
        issue_kinds[kind] = issue_kinds.get(kind, 0) + 1
    data["issue_kinds"] = issue_kinds
    data["tokens_per_second"] = stats.tokens_per_second
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("gateway", "llama"), required=True)
    parser.add_argument("--model", required=True, help="профиль из models в конфиге (backend=llama)")
    parser.add_argument("--tests", help="ID тестов через запятую")
    parser.add_argument("--base-url", default="http://127.0.0.1:8090", help="адрес шлюза")
    parser.add_argument(
        "--parallel", type=int, help="сколько чанков в полёте (llama: столько же слотов у сервера)"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--tag", default="")
    parser.add_argument("--no-think", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cfg = load_config(args.config)
    cfg.model = args.model
    if args.parallel:
        cfg.parallel = args.parallel
    only = [item.strip() for item in args.tests.split(",")] if args.tests else None
    cases = load_testbooks(ROOT / "testbooks", only=only)
    if not cases:
        raise ValueError("Не выбрано ни одного теста")

    if args.backend == "gateway":
        from gateway.vault import Vault

        vault = Vault("default")
        key = vault.backend.get_password(vault.service + ":local-key", "gateway")
        if not key:
            raise RuntimeError("Нет локального ключа шлюза в Credential Manager")
        inner = GatewayClient(args.base_url, cfg.model, key, timeout=cfg.timeout)
        available = inner.models()
        if cfg.model not in available:
            raise RuntimeError(f"Модель {cfg.model!r} недоступна; есть: {', '.join(available)}")
    else:
        # Сервер поднимает проект: профиль берётся из configs/default.yaml, там же
        # GGUF, контекст на слот и число слотов. Живой процесс с тем же профилем
        # переиспользуется, под другую модель сервер перезапускается.
        spec = server_spec(cfg, cfg.model, parallel=cfg.parallel)
        manager = get_manager(log_path=str(resolve_path("data/reports/llama-server.log")))
        inner = connect(
            spec,
            manager,
            temperature=cfg.temperature,
            timeout=cfg.timeout,
            think=False if args.no_think else None,
        )
        available = inner.models()
        if not inner.has_model():
            raise RuntimeError(
                f"Сервер отвечает не моделью {cfg.model!r}; на порту {spec.port}: "
                f"{', '.join(available) or 'никто'}"
            )

    client = TrackedClient(inner, args.backend)
    captured: dict[str, object] = {}
    current: list[str] = []
    original_translate = runner.translate_chapters

    def capture_translate(*translate_args, **translate_kwargs):
        stats, targets = original_translate(*translate_args, **translate_kwargs)
        if current:
            captured[current[0]] = stats
        return stats, targets

    runner.translate_chapters = capture_translate
    started = time.perf_counter()
    try:
        report = runner.run_eval(cases, cfg, client, progress=print)
    finally:
        runner.translate_chapters = original_translate
    wall_seconds = time.perf_counter() - started

    client_data = asdict(client.stats)
    samples = sorted(client.stats.latency_samples)
    client_data["latency_p50"] = samples[len(samples) // 2] if samples else 0.0
    client_data["latency_p95"] = samples[min(len(samples) - 1, int(len(samples) * 0.95))] if samples else 0.0
    client_data.pop("latency_samples")

    artifact = {
        "backend": args.backend,
        "gateway_base_url": args.base_url if args.backend == "gateway" else None,
        "model": cfg.model,
        "config": asdict(cfg),
        "tests": [case.id for case in cases],
        "created_at": report.created_at,
        "wall_seconds": wall_seconds,
        "client": client_data,
        "pipeline": {test_id: stats_dict(stats) for test_id, stats in captured.items()},
        "eval": runner.report_dict(report),
    }

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = f"_{safe_name(args.tag)}" if args.tag else ""
    prefix = args.out / f"{args.backend}_{safe_name(cfg.model)}_{stamp}{suffix}"
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{prefix}.json")
    json_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")

    marker_issues = sum(
        1
        for stats in captured.values()
        for issue in stats.issues
        if issue.message == "inline-разметка не сохранена"
    )
    fallback_blocks = sum(stats.fallbacks for stats in captured.values())
    failed_blocks = sum(stats.failed for stats in captured.values())
    md_path = Path(f"{prefix}.md")
    md_path.write_text(
        runner.markdown_report(report)
        + "\n\n## Сохранность разметки и запросы\n\n"
        + f"- Вызовов LLM: {client.stats.calls}\n"
        + f"- Ошибок запросов: {client.stats.errors}; HTTP 429: {client.stats.http_429}\n"
        + f"- Сырых несовпадений inline-маркеров: {client.stats.raw_inline_mismatches}\n"
        + f"- Сырых несовпадений `[[n]]`: {client.stats.raw_chunk_mismatches}\n"
        + f"- Битых закрывающих `/1]]`/`/1]`: {client.stats.malformed_closing_tokens}\n"
        + f"- Альтернативных скобок `〖1〗`/`【1】`: {client.stats.token_aliases}\n"
        + f"- Блоков, ушедших в одиночный fallback: {fallback_blocks}\n"
        + f"- Итоговых inline-ошибок после нормализации: {marker_issues}\n"
        + f"- Непереведённых/отклонённых блоков: {failed_blocks}\n"
        + f"- Медиана задержки запроса: {client_data['latency_p50']:.2f} c; p95: {client_data['latency_p95']:.2f} c\n"
        + f"- Полное время замера: {wall_seconds:.1f} c\n",
        encoding="utf-8",
    )

    print()
    print(runner.format_report(report))
    print(f"Вызовов: {client.stats.calls}; ошибок: {client.stats.errors}; 429: {client.stats.http_429}")
    print(
        "Разметка: "
        f"inline raw={client.stats.raw_inline_mismatches}, "
        f"chunk raw={client.stats.raw_chunk_mismatches}, "
        f"fallback blocks={fallback_blocks}, failed={failed_blocks}"
    )
    print(f"JSON: {json_path}")
    print(f"MD: {md_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GatewayError as exc:
        print(f"ОШИБКА ШЛЮЗА (HTTP {exc.status}): {exc}", file=sys.stderr)
        raise SystemExit(2)
    except LlamaError as exc:
        print(f"ОШИБКА LLAMA-SERVER: {exc}", file=sys.stderr)
        raise SystemExit(2)
