from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .config import PROJECT_ROOT, Config, load_config, resolve_path
from .documents.epub import EpubDocument
from .evaluation.corpus import load_testbooks
from .evaluation.runner import format_report, markdown_report, report_dict, run_eval
from .glossary.loader import load_glossary
from .llm.client import OllamaClient, OllamaError
from .pipeline.runner import Stats, translate_chapters
from .tm.store import TranslationMemory


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="translator",
        description="Локальный переводчик EPUB на Ollama",
    )
    parser.add_argument("--config", help="путь к YAML-конфигу (по умолчанию configs/default.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    translate = sub.add_parser("translate", help="перевести EPUB")
    translate.add_argument("input", help="путь к исходному EPUB")
    translate.add_argument("--out", help="путь к результату")
    translate.add_argument("--from", dest="source_lang", help="язык источника (en)")
    translate.add_argument("--to", dest="target_lang", help="язык перевода (ru)")
    translate.add_argument("--model", help="модель Ollama")
    translate.add_argument("--db", help="путь к SQLite-памяти переводов")
    translate.add_argument("--glossary", help="путь к YAML-глоссарию")
    translate.add_argument("--max-chars", type=int, help="максимум символов в чанке")
    translate.add_argument("--max-blocks", type=int, help="максимум блоков в чанке")
    translate.add_argument("--limit-chapters", type=int, help="перевести только первые N глав")
    translate.add_argument("--dry-run", action="store_true", help="только извлечь и посчитать, без LLM")
    translate.add_argument("--no-tm", action="store_true", help="не использовать память переводов")
    translate.add_argument(
        "--no-think", action="store_true", help="отключить рассуждения модели (think: false)"
    )

    evaluate = sub.add_parser("eval", help="оценить перевод на эталонных текстах")
    evaluate.add_argument("--testbooks", help="каталог с manifest.json и Txx_*.txt")
    evaluate.add_argument("--tests", help="ID тестов через запятую, например T01,T03")
    evaluate.add_argument("--model", help="модель Ollama")
    evaluate.add_argument("--out", help="каталог для отчётов (по умолчанию data/eval)")
    evaluate.add_argument("--max-chars", type=int, help="максимум символов в чанке")
    evaluate.add_argument("--max-blocks", type=int, help="максимум блоков в чанке")
    evaluate.add_argument(
        "--dry-run", action="store_true", help="только сверить корпус с манифестом, без LLM"
    )
    evaluate.add_argument(
        "--no-think", action="store_true", help="отключить рассуждения модели (think: false)"
    )

    sub.add_parser("check", help="проверить Ollama и модель")
    sub.add_parser("models", help="список локальных моделей")
    return parser


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    for field in ("source_lang", "target_lang", "model", "max_chars", "max_blocks"):
        value = getattr(args, field, None)
        if value is not None:
            setattr(cfg, field, value)
    return cfg


def _report(stats: Stats, output: Path | None, dry_run: bool) -> None:
    print()
    print(f"Глав: {stats.chapters}, сегментов: {stats.segments}")
    if dry_run:
        print(f"Из памяти: {stats.cached}, к переводу: {stats.pending}")
        return
    print(
        f"Из памяти: {stats.cached} | переведено: {stats.translated} | "
        f"fallback: {stats.fallbacks} | ошибок: {stats.failed}"
    )
    if stats.seconds > 0:
        print(
            f"LLM: {stats.seconds:.1f} c, {stats.eval_tokens} токенов, "
            f"{stats.tokens_per_second:.1f} tok/s"
        )
    if output:
        print(f"Файл: {output}")
    if stats.issues:
        print(f"QA: {len(stats.issues)} замечаний")
        for issue in stats.issues[:10]:
            print(f"  {issue.format()}")
        if len(stats.issues) > 10:
            print(f"  ... ещё {len(stats.issues) - 10}")


def _cmd_translate(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(load_config(Path(args.config) if args.config else None), args)
    document = EpubDocument(args.input)
    if not document.chapters:
        print("Ошибка: в EPUB не найдено текстовых глав", file=sys.stderr)
        return 1

    print(f"EPUB: {document.path.name}, глав с текстом: {len(document.chapters)}")

    selected = document.chapters[: args.limit_chapters] if args.limit_chapters else document.chapters
    tm = None
    if not args.no_tm:
        tm_path = resolve_path(args.db or cfg.tm_path)
        tm = TranslationMemory(tm_path, model=cfg.model)
        print(f"Память переводов: {tm_path} (записей: {tm.count()})")

    glossary_path = args.glossary
    if not glossary_path:
        default_glossary = PROJECT_ROOT / "glossary" / "names.yaml"
        glossary_path = str(default_glossary) if default_glossary.exists() else None
    glossary = load_glossary(glossary_path)
    if glossary:
        print(f"Глоссарий: {glossary_path} (терминов: {len(glossary.terms)}, имён: {len(glossary.keep)})")

    if args.dry_run:
        stats, _ = translate_chapters(selected, cfg, client=None, tm=tm, glossary=glossary)
        _report(stats, None, dry_run=True)
        if tm:
            tm.close()
        return 0

    client = OllamaClient(
        base_url=cfg.ollama_url,
        model=cfg.model,
        num_ctx=cfg.num_ctx,
        temperature=cfg.temperature,
        timeout=cfg.timeout,
        think=False if args.no_think else None,
    )
    if not client.has_model():
        print(
            f"Ошибка: модель '{cfg.model}' не найдена в Ollama. "
            f"Скачайте её: ollama pull {cfg.model}",
            file=sys.stderr,
        )
        if tm:
            tm.close()
        return 1

    stats, chapter_targets = translate_chapters(
        selected,
        cfg,
        client=client,
        tm=tm,
        glossary=glossary,
    )
    for chapter, translations in zip(selected, chapter_targets):
        chapter.apply(translations)

    output = Path(args.out) if args.out else document.path.with_name(
        f"{document.path.stem}.{cfg.target_lang}.epub"
    )
    document.save(output)
    _report(stats, output, dry_run=False)
    if tm:
        tm.close()
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(load_config(Path(args.config) if args.config else None), args)
    directory = Path(args.testbooks) if args.testbooks else PROJECT_ROOT / "testbooks"
    only = [item.strip().upper() for item in args.tests.split(",")] if args.tests else None
    cases = load_testbooks(directory, only)
    print(f"Эталоны: {directory}, тестов: {len(cases)}")

    if args.dry_run:
        for case in cases:
            print(
                f"  {case.id}: {len(case.en_blocks)} блоков EN, {len(case.ru_blocks)} блоков RU, "
                f"{len(case.groups)} групп"
            )
        return 0

    client = OllamaClient(
        base_url=cfg.ollama_url,
        model=cfg.model,
        num_ctx=cfg.num_ctx,
        temperature=cfg.temperature,
        timeout=cfg.timeout,
        think=False if args.no_think else None,
    )
    if not client.has_model():
        print(
            f"Ошибка: модель '{cfg.model}' не найдена в Ollama. "
            f"Скачайте её: ollama pull {cfg.model}",
            file=sys.stderr,
        )
        return 1

    report = run_eval(cases, cfg, client)
    print()
    print(format_report(report))

    out_dir = resolve_path(args.out or "data/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = cfg.model.replace(":", "_").replace("/", "_")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    md_path = out_dir / f"{slug}_{stamp}.md"
    json_path = out_dir / f"{slug}_{stamp}.json"
    md_path.write_text(markdown_report(report), encoding="utf-8")
    json_path.write_text(
        json.dumps(report_dict(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Отчёт: {md_path}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config) if args.config else None)
    client = OllamaClient(cfg.ollama_url, cfg.model)
    models = client.list_models()
    print(f"Ollama: {cfg.ollama_url} — отвечает, моделей: {len(models)}")
    if cfg.model in models or f"{cfg.model}:latest" in models:
        print(f"Модель: {cfg.model} — на месте")
        return 0
    print(f"Модель: {cfg.model} — НЕ найдена. Установите: ollama pull {cfg.model}", file=sys.stderr)
    return 1


def _cmd_models(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config) if args.config else None)
    client = OllamaClient(cfg.ollama_url, cfg.model)
    for name in client.list_models():
        marker = "  <- по умолчанию" if name.rstrip(":latest") == cfg.model.rstrip(":latest") else ""
        print(f"{name}{marker}")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "translate":
            return _cmd_translate(args)
        if args.command == "eval":
            return _cmd_eval(args)
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "models":
            return _cmd_models(args)
    except (OllamaError, FileNotFoundError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2
