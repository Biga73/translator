from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import zipfile
from dataclasses import asdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import yaml
from ebooklib.exceptions import EpubException

from .config import (
    DEFAULT_CONFIG,
    PROJECT_ROOT,
    SERVED_KEYS,
    Config,
    load_config,
    model_profile,
    resolve_path,
    server_spec,
    serving_record,
    used_models,
)
from .documents.loader import element_text, load_document, output_path
from .evaluation.corpus import load_testbooks
from .evaluation.runner import format_report, markdown_report, report_dict, run_eval
from .glossary.loader import default_glossary_path, load_glossary, load_pair_glossary
from .llm.client import LlamaClient, LlamaError, connect
from .llm.server import adoption_problem, get_manager, live_from_props
from .llm.prompts import ensure_lang
from .memory.analyzer import (
    MATERIAL_BUDGET,
    analyzer_num_ctx,
    analyze_book,
    build_material,
    default_memory_path,
    load_book_memory,
    memory_file,
)
from .memory.book import merge_memory, save_memory
from .memory.glossary import BATCH_SIZE, GLOSSARY_NUM_CTX, build_glossary
from .memory.index import book_stats, index_book, load_candidates, save_candidates
from .pipeline.runner import Stats, translate_chapters
from .quality.audit import VARIANT_KIND, audit_books, format_report as format_audit_report
from .quality.semantic import scan_semantic
from .quality.repair import collect_sources, load_report, report_mismatch, select_findings
from .quality.runlog import (
    IssueLog,
    append_jsonl,
    artifact_key,
    artifact_stem,
    audit_report_path,
    file_sha256,
    fix_issues_log_path,
    fixes_log_path,
    issues_log_path,
    load_json,
    log_file,
    now_iso,
    read_run_log,
    reports_dir,
    run_log_path,
    same_file,
    write_json,
)
from . import support, system, weights
from .tm.store import TranslationMemory
from .verbatim import same_translation

# Ориентир для предупреждения в `check`: произведение ctx × слотов, которое llama.cpp
# просит у GPU. На RTX 3090 24 ГБ больше 16k токенов контекста — KV-память начинает
# вытеснять слои на CPU.
VRAM_CTX_LIMIT = 16384


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="translator",
        description="Локальный переводчик книг (EPUB/DOCX) на llama.cpp",
    )
    parser.add_argument("--config", help="путь к YAML-конфигу (по умолчанию configs/default.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    translate = sub.add_parser("translate", help="перевести книгу (EPUB/DOCX)")
    translate.add_argument("input", help="путь к исходному EPUB или DOCX")
    translate.add_argument("--out", help="путь к результату")
    translate.add_argument("--from", dest="source_lang", help="язык источника: en, ru, uk")
    translate.add_argument("--to", dest="target_lang", help="язык перевода: en, ru, uk")
    translate.add_argument("--model", help="профиль модели из configs/default.yaml (models.*)")
    translate.add_argument("--db", help="путь к SQLite-памяти переводов")
    translate.add_argument("--glossary", help="путь к YAML-глоссарию")
    translate.add_argument("--memory", help="путь к YAML-памяти книги (по умолчанию data/memory)")
    translate.add_argument(
        "--no-memory", action="store_true", help="не подмешивать Book Memory в промпт"
    )
    translate.add_argument("--max-chars", type=int, help="максимум символов в чанке")
    translate.add_argument("--max-blocks", type=int, help="максимум блоков в чанке")
    translate.add_argument(
        "--parallel",
        type=int,
        help="сколько чанков переводить одновременно (по умолчанию — профиль модели)",
    )
    translate.add_argument(
        "--ctx",
        dest="num_ctx",
        metavar="CTX",
        type=int,
        help="контекст на слот (по умолчанию — профиль модели)",
    )
    translate.add_argument("--limit-chapters", type=int, help="перевести только первые N глав")
    translate.add_argument("--dry-run", action="store_true", help="только извлечь и посчитать, без LLM")
    translate.add_argument("--no-tm", action="store_true", help="не использовать память переводов")
    translate.add_argument(
        "--no-auto-fix",
        action="store_true",
        help="не исправлять ошибки аудита после перевода",
    )
    translate.add_argument(
        "--no-think", action="store_true", help="отключить рассуждения модели (think: false)"
    )

    evaluate = sub.add_parser("eval", help="оценить перевод на эталонных текстах")
    evaluate.add_argument("--testbooks", help="каталог с manifest.json и Txx_*.txt")
    evaluate.add_argument("--tests", help="ID тестов через запятую, например T01,T03")
    evaluate.add_argument("--model", help="профиль модели из configs/default.yaml (models.*)")
    evaluate.add_argument("--out", help="каталог для отчётов (по умолчанию data/eval)")
    evaluate.add_argument("--max-chars", type=int, help="максимум символов в чанке")
    evaluate.add_argument("--max-blocks", type=int, help="максимум блоков в чанке")
    evaluate.add_argument(
        "--dry-run", action="store_true", help="только сверить корпус с манифестом, без LLM"
    )
    evaluate.add_argument(
        "--no-think", action="store_true", help="отключить рассуждения модели (think: false)"
    )

    memory = sub.add_parser("memory", help="построить Book Memory (имена, термины, стиль)")
    memory.add_argument("input", help="путь к исходному EPUB или DOCX")
    memory.add_argument("--out", help="куда сохранить YAML (по умолчанию data/memory/<имя>.yaml)")
    memory.add_argument("--from", dest="source_lang", help="язык источника: en, ru, uk")
    memory.add_argument("--to", dest="target_lang", help="язык перевода: en, ru, uk")
    memory.add_argument("--model", help="профиль модели из configs/default.yaml (models.*)")
    memory.add_argument("--limit-chapters", type=int, help="анализировать только первые N глав")
    memory.add_argument("--budget", type=int, help="символов выжимки на всю книгу")
    memory.add_argument("--dry-run", action="store_true", help="показать выжимку без LLM")
    memory.add_argument(
        "--no-think", action="store_true", help="отключить рассуждения модели (think: false)"
    )

    index = sub.add_parser("index", help="найти кандидатов в глоссарий по всему тексту (без LLM)")
    index.add_argument("input", help="путь к исходному EPUB или DOCX")
    index.add_argument("--out", help="JSON с кандидатами (по умолчанию data/glossary)")
    index.add_argument("--min-count", type=int, default=2, help="минимальная частота (2)")
    index.add_argument(
        "--lowercase-min-count",
        type=int,
        default=8,
        help="минимальная частота строчных терминов (8; 0 — выключить)",
    )
    index.add_argument(
        "--max-lowercase", type=int, default=200, help="сколько строчных терминов добавить (200)"
    )
    index.add_argument("--limit", type=int, default=50, help="сколько кандидатов показать")
    index.add_argument("--dry-run", action="store_true", help="не сохранять JSON")

    glossary = sub.add_parser(
        "glossary", help="собрать глоссарий по всей книге: индекс + LLM, без ручных правок"
    )
    glossary.add_argument("input", help="путь к исходному EPUB или DOCX")
    glossary.add_argument(
        "--out", help="YAML памяти книги (по умолчанию data/memory/<имя>.yaml)"
    )
    glossary.add_argument("--candidates", help="готовый JSON кандидатов (иначе построить заново)")
    glossary.add_argument(
        "--checkpoint",
        help="файл контрольной точки (по умолчанию data/glossary/<имя>.partial.json)",
    )
    glossary.add_argument("--from", dest="source_lang", help="язык источника: en, ru, uk")
    glossary.add_argument("--to", dest="target_lang", help="язык перевода: en, ru, uk")
    glossary.add_argument(
        "--model",
        help="профиль классификации (по умолчанию glossary_model из конфига)",
    )
    glossary.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="кандидатов в запросе (40)")
    glossary.add_argument("--min-count", type=int, default=2, help="минимальная частота имён (2)")
    glossary.add_argument(
        "--lowercase-min-count", type=int, default=8, help="минимальная частота строчных терминов (8)"
    )
    glossary.add_argument(
        "--max-lowercase", type=int, default=200, help="сколько строчных терминов добавить (200)"
    )
    glossary.add_argument("--limit", type=int, help="обработать только первые N кандидатов")
    glossary.add_argument("--fresh", action="store_true", help="игнорировать контрольную точку")
    glossary.add_argument("--dry-run", action="store_true", help="показать кандидатов без LLM")
    glossary.add_argument(
        "--think", action="store_true", help="включить рассуждения (по умолчанию выключены)"
    )

    audit = sub.add_parser(
        "audit", help="проверить готовый перевод: блоки, пустоты, числа, глоссарий"
    )
    audit.add_argument("source", help="исходная книга (EPUB/DOCX)")
    audit.add_argument("output", help="переведённая книга (EPUB/DOCX)")
    audit.add_argument("--memory", help="YAML памяти книги (по умолчанию data/memory)")
    audit.add_argument("--chapters", type=int, help="проверить только первые N глав")
    audit.add_argument("--json", help="сохранить отчёт в JSON")
    audit.add_argument("--max-examples", type=int, default=15, help="сколько замечаний показать (15)")
    audit.add_argument(
        "--strict", action="store_true", help="предупреждения тоже считать ошибкой"
    )
    audit.add_argument("--glossary", help="путь к YAML-глоссарию")
    audit.add_argument("--no-glossary", action="store_true", help="не проверять глоссарий")
    audit.add_argument(
        "--semantic",
        action="store_true",
        help=(
            "судьёй сравнить каждый блок с исходником: медленно, требует сервера модели, "
            "замечания идут предупреждениями"
        ),
    )
    audit.add_argument("--semantic-model", help="профиль судьи (по умолчанию рабочая модель)")
    audit.add_argument(
        "--semantic-workers", type=int, help="запросов судьи в полёте (по умолчанию — слоты профиля)"
    )

    fix = sub.add_parser(
        "fix", help="перевести заново только проблемные блоки (по отчёту audit)"
    )
    fix.add_argument("source", help="исходная книга (EPUB/DOCX)")
    fix.add_argument("--output", help="переведённая книга (по умолчанию из журнала прогона)")
    fix.add_argument(
        "--report", help="JSON отчёта audit (по умолчанию аудит выполняется заново)"
    )
    fix.add_argument("--audit-json", help="куда сохранить новый отчёт audit")
    fix.add_argument(
        "--trust-addressing",
        action="store_true",
        help=(
            "брать блоки по номерам из отчёта, не сверяя отчёт с книгой: нужно для "
            "своего JSON без фрагментов исходника"
        ),
    )
    fix.add_argument(
        "--severity",
        choices=["error", "all"],
        default="error",
        help="error — только ошибки, all — ещё и предупреждения (error)",
    )
    fix.add_argument(
        "--kinds", help="виды замечаний через запятую, например «числа,длина»"
    )
    fix.add_argument("--model", help="профиль модели (по умолчанию из журнала прогона)")
    fix.add_argument("--db", help="путь к SQLite-памяти переводов")
    fix.add_argument(
        "--memory", help="YAML памяти книги (по умолчанию из журнала прогона)"
    )
    fix.add_argument("--glossary", help="путь к YAML-глоссарию")
    fix.add_argument("--chapters", type=int, help="чинить только первые N глав")
    fix.add_argument(
        "--parallel",
        type=int,
        help="сколько чанков переводить одновременно (по умолчанию — профиль модели)",
    )
    fix.add_argument(
        "--ctx",
        dest="num_ctx",
        metavar="CTX",
        type=int,
        help="контекст на слот (по умолчанию — профиль модели)",
    )
    fix.add_argument(
        "--max-examples", type=int, default=15, help="сколько замечаний показать (15)"
    )
    fix.add_argument("--dry-run", action="store_true", help="показать блоки, не трогать память")
    fix.add_argument(
        "--no-think", action="store_true", help="отключить рассуждения модели (think: false)"
    )
    fix.add_argument("--think", action="store_true", help="включить рассуждения модели")

    sub.add_parser("doctor", help="разобрать машину и предложить, какие веса качать")
    sub.add_parser("check", help="проверить конфиг, файлы моделей и порт сервера")
    sub.add_parser("models", help="список профилей моделей и кто из них на ходу")

    weight = sub.add_parser(
        "weights", help="скачать веса и бинарник llama-server, на которые ссылается конфиг"
    )
    weight.add_argument(
        "names",
        nargs="*",
        help="профиль модели или llama-server; без имён — недостающее для перевода и глоссария",
    )
    weight.add_argument(
        "--dir", help="папка выгрузки (по умолчанию models_dir из конфига, data/models)"
    )
    weight.add_argument(
        "--variant",
        help="сборка llama.cpp: cuda-12.4, cuda-13.5, cpu, vulkan (по умолчанию — по nvidia-smi)",
    )
    weight.add_argument(
        "--list", action="store_true", help="только показать каталог — весь реестр профилей"
    )
    weight.add_argument("--force", action="store_true", help="скачать заново, даже если файл уже есть")

    report = sub.add_parser(
        "report",
        help="открыть GitHub issue с уже собранным окружением и текстом ошибки",
    )
    report.add_argument("--text", help="что произошло; по умолчанию — из журнала последнего прогона")
    report.add_argument(
        "--command",
        dest="command_line",
        help="команда, на которой упало (по умолчанию — восстановим из журнала)",
    )
    report.add_argument("--book", help="исходная книга: в отчёт попадёт только имя файла")
    report.add_argument("--no-open", action="store_true", help="не открывать браузер, только показать ссылку")
    return parser


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    for field in ("source_lang", "target_lang", "model", "max_chars", "max_blocks", "parallel"):
        value = getattr(args, field, None)
        if value is not None:
            setattr(cfg, field, value)
    cfg.source_lang = ensure_lang(cfg.source_lang, "язык источника")
    cfg.target_lang = ensure_lang(cfg.target_lang, "язык перевода")
    if cfg.source_lang == cfg.target_lang:
        raise ValueError("Язык источника и перевода совпадают")
    return cfg


def _llm_client(
    cfg: Config,
    model: str | None = None,
    *,
    num_ctx: int | None = None,
    parallel: int | None = None,
    think: bool | None = None,
    temperature: float | None = None,
) -> LlamaClient:
    """Поднять llama-server под профиль модели и вернуть клиента.

    Живой сервер с тем же профилем переиспользуется; сервер, оставшийся от умершей
    студии или поднятый вручную, подхватывается, если совпадают веса, chat-шаблон и
    ёмкость. Под другую модель процесс перезапускается — две такие модели в VRAM не
    помещаются.

    Сервер строит `server_spec`: явный аргумент командной строки важнее профиля,
    профиль важнее общих `num_ctx`/`parallel`. Раннер читает число чанков в полёте
    из `cfg.parallel`, поэтому пишем результат обратно — иначе нити слали бы три
    запроса в один слот (инвариант 16).
    """
    spec = server_spec(cfg, model or cfg.model, num_ctx=num_ctx, parallel=parallel)
    cfg.parallel = max(1, int(spec.parallel or 1))
    if think is None:
        # Инвариант 9: gemma4-31b рассуждает, и без выключенного think ответ дороже
        # впятеро. Флаг командной строки остаётся важнее профиля.
        think = model_profile(cfg, model or cfg.model).get("think")
    print(f"Сервер: {spec.alias} — слотов {spec.parallel}, ctx на слот {spec.ctx}")
    manager = get_manager(log_path=str(resolve_path("data/reports/llama-server.log")))
    client = connect(
        spec,
        manager,
        temperature=cfg.temperature if temperature is None else temperature,
        timeout=cfg.timeout,
        think=think,
    )
    state = manager.status()
    if state.get("adopted"):
        # Сервер поднят не этим процессом — вахта, оставшаяся от студийного запуска
        # или поднятая вручную из scripts\llama-server.cmd. GGUF не перечитывается,
        # но и цифры профиля в журнале остаются цифрами профиля.
        print(
            f"Сервер уже стоял на порту {spec.port}: «{state.get('alias')}» "
            f"({state.get('build') or 'сборка неизвестна'}), слотов "
            f"{state.get('parallel')}, ctx на слот {state.get('ctx')} — работаю с ним"
        )
    return client


def _resolve_glossary_path(
    path: str | None, source_lang: str = "en", target_lang: str = "ru"
) -> str | None:
    if path:
        return path
    default = default_glossary_path(source_lang, target_lang)
    return str(default) if default else None


def _candidates_path(document_path: str | Path) -> Path:
    """Файл кандидатов глоссария: его пишет `index`, его же перечитывает `glossary`.

    Языка в имени нет: кандидатов ищет индексатор по исходному тексту, языком
    пары занимается классификация.
    """
    return PROJECT_ROOT / "data" / "glossary" / f"{artifact_stem(document_path)}.candidates.json"


def _serving_of(cfg: Config, model: str, *, num_ctx=None, parallel=None) -> dict:
    """Режим сервинга для журнала прогона.

    Пустой профиль или кривой ключ не должны ронять запись перевода, который уже
    сохранён: журнал — это наблюдение, а не условие успеха прогона.
    """
    try:
        return serving_record(server_spec(cfg, model, num_ctx=num_ctx, parallel=parallel))
    except ValueError:
        return {}


def _report(stats: Stats, output: Path | None, dry_run: bool, progress=print) -> None:
    progress()
    progress(f"Глав: {stats.chapters}, сегментов: {stats.segments}")
    if dry_run:
        progress(f"Из памяти: {stats.cached}, к переводу: {stats.pending}")
        return
    progress(
        f"Из памяти: {stats.cached} | переведено: {stats.translated} | "
        f"fallback: {stats.fallbacks} | ошибок: {stats.failed}"
    )
    if stats.verbatim:
        progress(f"Оставлено дословно: {stats.verbatim} (числа, URL, копирайт, аббревиатуры)")
    if stats.inline_restored:
        progress(
            f"Маркеры inline: восстановлены по шаблону без запроса — {stats.inline_restored}"
        )
    if stats.tm_degraded:
        progress(
            f"Из памяти без разметки: {stats.tm_degraded} "
            "(модель не вернула теги; блок помечен в памяти переводов)"
        )
    if stats.inline_retried:
        progress(
            f"Маркеры inline: повторено {stats.inline_retried}, "
            f"вернулось с повтора {stats.inline_kept}"
        )
    if stats.seconds > 0:
        overlap = (
            f", запросы модели {stats.llm_seconds:.1f} c"
            if stats.llm_seconds > stats.seconds * 1.2
            else ""
        )
        progress(
            f"Перевод: {stats.seconds:.1f} c{overlap}, {stats.eval_tokens} токенов, "
            f"{stats.tokens_per_second:.1f} tok/s"
        )
    if output:
        progress(f"Файл: {output}")
    if stats.issues:
        progress(f"QA: {len(stats.issues)} замечаний")
        for issue in stats.issues[:10]:
            progress(f"  {issue.format()}")
        if len(stats.issues) > 10:
            progress(f"  ... ещё {len(stats.issues) - 10}")


def _auto_fix_after_translate(
    document,
    output: Path,
    memory,
    cfg: Config,
    args: argparse.Namespace,
    keep: tuple[str, ...] = (),
    terms: dict[str, str] | None = None,
) -> None:
    """Аудит свежего перевода и одна точечная правка ошибок.

    Предупреждения остаются на ручной разбор: половина из них — легитимный
    текст (имена, URL), и автоматический проход только тратил бы модель.
    `keep` и `terms` — имена и термины глоссария, по которым шёл перевод;
    аудит судит той же мерой, иначе законное имя всплывает «не переведено»,
    а термин без перевода остаётся незамеченным.
    """
    report = audit_books(
        document.path,
        output,
        memory=memory,
        chapter_limit=args.limit_chapters,
        keep=keep,
        terms=terms,
    )
    report_path = audit_report_path(document.path, cfg.target_lang)
    write_json(report_path, report.to_dict())
    print()
    print(format_audit_report(report, 15))
    print(f"Отчёт: {report_path}")
    if not report.errors:
        print("Ошибок нет — правка не нужна")
        return

    argv = [
        "fix",
        str(document.path),
        "--output",
        str(output),
        "--report",
        str(report_path),
        "--severity",
        "error",
        "--model",
        cfg.model,
    ]
    # Явный флаг перевода обязан дойти и до правки: иначе автоисправление подняло бы
    # сервер по профилю, а не по тем слотам и контексту, на которых шёл перевод.
    if args.parallel:
        argv += ["--parallel", str(args.parallel)]
    if args.num_ctx:
        argv += ["--ctx", str(args.num_ctx)]
    if args.limit_chapters:
        argv += ["--chapters", str(args.limit_chapters)]
    # Глоссарий перевода обязан дойти до правки: без него `fix` сверял бы дословные
    # блоки по общему файлу пары, а не по тому списку имён, что принял прогон.
    if args.glossary:
        argv += ["--glossary", str(args.glossary)]
    if args.config:
        argv = ["--config", str(args.config), *argv]
    print()
    print(f"Автоисправление: ошибок {len(report.errors)}")
    try:
        code = _cmd_fix(_build_parser().parse_args(argv))
    except Exception as exc:  # noqa: BLE001 - перевод уже сохранён
        print(f"Автоисправление не выполнено: {exc}", file=sys.stderr)
        return
    if code != 0:
        print(
            "Автоисправление не выполнено — книга сохранена как есть",
            file=sys.stderr,
        )
        return
    after = audit_books(
        document.path,
        output,
        memory=memory,
        chapter_limit=args.limit_chapters,
        keep=keep,
        terms=terms,
    )
    write_json(report_path, after.to_dict())
    print(
        f"После автоисправления: ошибок {len(after.errors)}, "
        f"предупреждений {len(after.warnings)}"
    )
    for finding in after.errors[:10]:
        print(f"  {finding.format()}")
    if len(after.errors) > 10:
        print(f"  … ещё {len(after.errors) - 10}")


def _cmd_translate(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(load_config(Path(args.config) if args.config else None), args)
    document = load_document(args.input)
    if not document.chapters:
        print("Ошибка: в книге не найдено текстовых глав", file=sys.stderr)
        return 1

    print(f"Книга: {document.path.name}, глав с текстом: {len(document.chapters)}")

    output = Path(args.out) if args.out else output_path(document.path, cfg.target_lang)
    if same_file(output, document.path):
        print(
            f"Ошибка: файл результата совпадает с исходником: {output}",
            file=sys.stderr,
        )
        return 1

    selected = document.chapters[: args.limit_chapters] if args.limit_chapters else document.chapters
    tm = None
    tm_path = None
    if not args.no_tm:
        tm_path = resolve_path(args.db or cfg.tm_path)
        tm = TranslationMemory(tm_path, model=cfg.model)
        print(f"Память переводов: {tm_path} (записей: {tm.count()})")

    glossary_path = _resolve_glossary_path(args.glossary, cfg.source_lang, cfg.target_lang)
    glossary = load_glossary(glossary_path)
    if glossary:
        print(f"Глоссарий: {glossary_path} (терминов: {len(glossary.terms)}, имён: {len(glossary.keep)})")

    memory = None
    memory_path = None
    if not args.no_memory:
        memory_path = (
            Path(args.memory)
            if args.memory
            else memory_file(document.path, cfg.target_lang)
        )
        if memory_path.exists():
            memory = load_book_memory(
                memory_path,
                document.path,
                progress=print,
                source_lang=cfg.source_lang,
                target_lang=cfg.target_lang,
            )
            if memory:
                print(
                    f"Память книги: {memory_path} "
                    f"(персонажей: {len(memory.characters)}, терминов: {len(memory.terms)})"
                )
                if memory.sha256 and memory.sha256 != file_sha256(document.path):
                    print("  Внимание: память построена для другой версии файла, проверьте имена и термины")
        elif args.memory:
            print(f"Ошибка: файл памяти не найден: {memory_path}", file=sys.stderr)
            if tm:
                tm.close()
            return 1

    if args.dry_run:
        stats, _ = translate_chapters(
            selected, cfg, client=None, tm=tm, glossary=glossary, memory=memory
        )
        _report(stats, None, dry_run=True)
        if tm:
            tm.close()
        return 0

    think = False if args.no_think else None

    def client_factory():
        # Сервер поднимается лениво: если весь текст уже в памяти переводов,
        # повторный запуск не требует ни весов, ни llama-server.
        return _llm_client(
            cfg,
            cfg.model,
            num_ctx=args.num_ctx,
            parallel=args.parallel,
            think=think,
        )

    issue_log = IssueLog(issues_log_path(document.path, cfg.target_lang), selected)
    started = now_iso()
    try:
        stats, chapter_targets = translate_chapters(
            selected,
            cfg,
            client_factory=client_factory,
            tm=tm,
            glossary=glossary,
            memory=memory,
            on_issue=issue_log,
        )
    except LlamaError as exc:
        # Ошибка поднятия сервера приходит из раннера: клиент создаётся лениво,
        # когда в памяти переводов нашлась работа. Ловим ради закрытия TM:
        # main() печатает это же сообщение одной строкой.
        print(f"Ошибка: {exc}", file=sys.stderr)
        if tm:
            tm.close()
        return 1
    for chapter, translations in zip(selected, chapter_targets):
        chapter.apply(translations)

    document.save(output)
    _report(stats, output, dry_run=False)
    run_path = write_json(
        run_log_path(document.path, cfg.target_lang),
        {
            "command": "translate",
            "source": str(document.path),
            "source_sha256": file_sha256(document.path),
            "output": str(output),
            "model": cfg.model,
            "think": think,
            "source_lang": cfg.source_lang,
            "target_lang": cfg.target_lang,
            "tm": str(tm_path) if tm_path else None,
            "memory": str(memory_path) if memory else None,
            "glossary": glossary_path,
            "limit_chapters": args.limit_chapters,
            "started": started,
            "finished": now_iso(),
            # Профиль сервинга рядом со статистикой: без него прогон неотличим от
            # прогона с другими слотами, ctx или глубиной спекуляции.
            "serving": _serving_of(cfg, cfg.model, num_ctx=args.num_ctx, parallel=args.parallel),
            "stats": stats.as_dict(),
            "issues_file": str(issue_log.path),
        },
    )
    print(f"Журнал: {run_path}")
    if tm:
        tm.close()
    if args.no_auto_fix:
        return 0
    if not tm:
        print("Автоисправление пропущено: память переводов отключена (--no-tm)")
        return 0
    _auto_fix_after_translate(
        document,
        output,
        memory,
        cfg,
        args,
        keep=tuple(glossary.keep) if glossary else (),
        terms=glossary.terms if glossary else None,
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(load_config(Path(args.config) if args.config else None), args)
    # Оценка сравнивает качество, а не скорость: чанки идут по одному, чтобы замеры
    # оставались сопоставимы с прежними отчётами, а `gemma4-31b` не делила VRAM на слоты.
    cfg.parallel = 1
    directory = Path(args.testbooks) if args.testbooks else PROJECT_ROOT / "testbooks"
    only = [item.strip().upper() for item in args.tests.split(",")] if args.tests else None
    cases = load_testbooks(directory, only)
    pairs = sorted({f"{case.source_lang}→{case.target_lang}" for case in cases})
    print(f"Эталоны: {directory}, тестов: {len(cases)}, пара {'/'.join(pairs)}")

    if args.dry_run:
        for case in cases:
            print(
                f"  {case.id}: {len(case.en_blocks)} блоков EN, {len(case.ru_blocks)} блоков RU, "
                f"{len(case.groups)} групп"
            )
        return 0

    # parallel передаём явно (cfg.parallel = 1 выше): замеры обязаны оставаться
    # сопоставимыми с прежними отчётами, поэтому профиль не включает параллельность.
    # Контекст же, наоборот, берём из профиля — он и есть потолок KV-памяти модели.
    client = _llm_client(cfg, cfg.model, parallel=cfg.parallel, think=False if args.no_think else None)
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


def _cmd_memory(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(load_config(Path(args.config) if args.config else None), args)
    document = load_document(args.input)
    if not document.chapters:
        print("Ошибка: в книге не найдено текстовых глав", file=sys.stderr)
        return 1

    chapters = document.chapters[: args.limit_chapters] if args.limit_chapters else document.chapters
    budget = args.budget or MATERIAL_BUDGET
    title = document.metadata("title")
    author = document.metadata("creator")
    print(f"Книга: {document.path.name}, глав: {len(chapters)}, бюджет выжимки: {budget} символов")

    # Выжимка строится до клиента: по её фактической длине считается окно слота,
    # поэтому dry-run и настоящий прогон видят один и тот же материал.
    material = build_material(chapters, budget)
    if args.dry_run:
        print(f"Выжимка: {len(material)} символов\n")
        print(material[:3000])
        if len(material) > 3000:
            print(f"… ещё {len(material) - 3000} символов")
        return 0

    # Выжимка книги — один запрос на весь материал: слоты не плодим, иначе
    # KV-память на широкий ctx в трёх слотах вытеснит слои на CPU. Окно берётся
    # из фактической выжимки: константа с потолка резала ответ по краю контекста
    # и занимала VRAM вдвое больше нужного на коротких книгах.
    profile = model_profile(cfg, cfg.model)
    profile_ctx = int(profile.get("ctx") or cfg.num_ctx)
    profile_slots = int(profile.get("parallel") or cfg.parallel or 1)
    num_ctx = max(profile_ctx, analyzer_num_ctx(material, len(chapters)))
    # Сравниваются окна целиком, а не на слот: профиль мерил VRAM при
    # ctx × parallel, и три слота по 4096 дают больше KV-памяти, чем один
    # широкий слот запроса.
    profile_window = profile_ctx * max(profile_slots, 1)
    if num_ctx > profile_window:
        vram = profile.get("vram")
        measured = (
            f"профиль мерил пик {vram} ГиБ" if vram else "пик VRAM для профиля не записан"
        )
        print(
            f"Внимание: окно сервера {num_ctx} токенов больше профильного "
            f"{profile_window} (ctx {profile_ctx} × слотов {profile_slots}) — "
            f"{measured}, карта может не вытянуть поднятый контекст"
        )
    client = _llm_client(
        cfg,
        cfg.model,
        num_ctx=num_ctx,
        parallel=1,
        think=False if args.no_think else None,
    )

    print(f"Анализ книги моделью {cfg.model}…")
    memory = analyze_book(
        chapters,
        title=title,
        author=author,
        client=client,
        target_lang=cfg.target_lang,
        source_lang=cfg.source_lang,
        source=document.path.name,
        sha256=file_sha256(document.path),
        budget=budget,
    )
    output = (
        Path(args.out)
        if args.out
        else default_memory_path(document.path, cfg.target_lang)
    )
    # Ручные правки берём из файла, который книга использует сейчас (в том числе под
    # старым именем без формата), а пишем под новый ключ: память одноимённой книги
    # из другой папки от этого не меняется.
    origin = Path(args.out) if args.out else memory_file(document.path, cfg.target_lang)
    previous = (
        load_book_memory(
            origin,
            document.path,
            progress=print,
            source_lang=cfg.source_lang,
            target_lang=cfg.target_lang,
        )
        if origin.exists()
        else None
    )
    if previous is not None and previous.sha256 and previous.sha256 != memory.sha256:
        print(
            f"Внимание: {origin.name} собран для другого файла — правки не переношу.",
            file=sys.stderr,
        )
        previous = None
    if previous is not None:
        memory = merge_memory(previous, memory)
        print(f"Сохранены ручные правки из {origin.name}")
    save_memory(memory, output)
    print(
        f"Готово: {output} "
        f"(персонажей: {len(memory.characters)}, терминов: {len(memory.terms)}, "
        f"стилевых правил: {len(memory.style)})"
    )
    if memory.style:
        for rule in memory.style:
            print(f"  стиль: {rule}")
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    document = load_document(args.input)
    if not document.chapters:
        print("Ошибка: в книге не найдено текстовых глав", file=sys.stderr)
        return 1

    chars, words = book_stats(document.chapters)
    candidates = index_book(
        document.chapters,
        min_count=args.min_count,
        lowercase_min_count=args.lowercase_min_count,
        max_lowercase=args.max_lowercase,
    )
    lowercase = sum(1 for candidate in candidates if candidate.kind == "term")
    print(f"Книга: {document.path.name} — {chars} символов, {words} слов")
    print(
        f"Кандидатов: {len(candidates)} (частых имён: {len(candidates) - lowercase}, "
        f"строчных терминов: {lowercase})"
    )

    for candidate in candidates[: args.limit]:
        context = candidate.contexts[0] if candidate.contexts else ""
        if len(context) > 100:
            context = context[:99] + "…"
        print(f"{candidate.count:6}  {candidate.kind:9}  {candidate.text}")
        if context:
            print(f"        {context}")

    if args.dry_run:
        return 0

    output = (
        Path(args.out) if args.out else _candidates_path(document.path)
    )
    save_candidates(
        candidates,
        output,
        source=document.path.name,
        sha256=file_sha256(document.path),
        chars=chars,
        words=words,
        min_count=args.min_count,
    )
    print(f"Файл: {output}")
    return 0


def _cmd_glossary(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(load_config(Path(args.config) if args.config else None), args)
    document = load_document(args.input)
    if not document.chapters:
        print("Ошибка: в книге не найдено текстовых глав", file=sys.stderr)
        return 1

    sha = file_sha256(document.path)
    if args.candidates:
        candidates, meta = load_candidates(args.candidates)
        print(f"Кандидаты: {args.candidates} — {len(candidates)}")
        if meta.get("sha256") and meta["sha256"] != sha:
            print("  Внимание: JSON построен для другой версии файла, проверьте термины")
    else:
        chars, words = book_stats(document.chapters)
        candidates = index_book(
            document.chapters,
            min_count=args.min_count,
            lowercase_min_count=args.lowercase_min_count,
            max_lowercase=args.max_lowercase,
        )
        lowercase = sum(1 for candidate in candidates if candidate.kind == "term")
        print(
            f"Книга: {document.path.name} — {chars} символов, {words} слов; "
            f"кандидатов: {len(candidates)} "
            f"(имён: {len(candidates) - lowercase}, строчных терминов: {lowercase})"
        )
        if not args.dry_run:
            candidates_path = _candidates_path(document.path)
            save_candidates(
                candidates,
                candidates_path,
                source=document.path.name,
                sha256=sha,
                chars=chars,
                words=words,
                min_count=args.min_count,
            )
            print(f"Кандидаты: {candidates_path}")

    if args.limit:
        candidates = candidates[: args.limit]
        print(f"Ограничение: первые {len(candidates)} кандидатов")

    if args.dry_run:
        for candidate in candidates[:25]:
            context = candidate.contexts[0] if candidate.contexts else ""
            if len(context) > 100:
                context = context[:99] + "…"
            print(f"{candidate.count:6}  {candidate.kind:9}  {candidate.text}")
            if context:
                print(f"        {context}")
        batches = (len(candidates) + args.batch_size - 1) // args.batch_size
        print(f"Батчей по {args.batch_size}: {batches}")
        return 0

    model = args.model or cfg.glossary_model or cfg.model
    # think остаётся именно False, а не None: рассуждения портят строгий JSON и
    # вчетверо замедляют классификацию. Батчи идут по одному — слот не нужен.
    client = _llm_client(
        cfg,
        model,
        num_ctx=max(cfg.num_ctx, GLOSSARY_NUM_CTX),
        parallel=1,
        think=True if args.think else False,
    )

    output = (
        Path(args.out)
        if args.out
        else default_memory_path(document.path, cfg.target_lang)
    )
    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint
        else PROJECT_ROOT
        / "data"
        / "glossary"
        / f"{artifact_key(document.path, cfg.target_lang)}.glossary.partial.json"
    )
    origin = Path(args.out) if args.out else memory_file(document.path, cfg.target_lang)
    existing = (
        load_book_memory(
            origin,
            document.path,
            progress=print,
            source_lang=cfg.source_lang,
            target_lang=cfg.target_lang,
        )
        if origin.exists()
        else None
    )
    if existing is not None and existing.sha256 and existing.sha256 != sha:
        print(
            f"Внимание: {origin.name} собран для другого файла — правки не переношу.",
            file=sys.stderr,
        )
        existing = None

    print(f"Классификация моделью {model} (батч {args.batch_size})…")
    result = build_glossary(
        candidates,
        client,
        target_lang=cfg.target_lang,
        source_lang=cfg.source_lang,
        title=document.metadata("title"),
        author=document.metadata("creator"),
        source=document.path.name,
        sha256=sha,
        model=model,
        batch_size=args.batch_size,
        checkpoint=checkpoint,
        resume=not args.fresh,
        limit=None,
        log=print,
    )
    if existing:
        result.memory = merge_memory(existing, result.memory)
        print(f"Сохранены ручные правки из {origin.name}")

    save_memory(result.memory, output)
    print()
    print(
        f"Готово: {output} — персонажей: {len(result.memory.characters)}, "
        f"терминов: {len(result.memory.terms)}"
    )
    print(
        f"Пропущено: {result.skipped} | батчей: {result.batches} | "
        f"время: {result.seconds:.0f} c"
    )
    if result.failed:
        print(f"Не разобрано: {len(result.failed)}")
        for line in result.failed[:5]:
            print(f"  {line}")
    if result.unanswered:
        print(f"Модель не ответила по {len(result.unanswered)} кандидатам, повторный запуск их доберёт")
        for text in result.unanswered[:5]:
            print(f"  {text}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config) if args.config else None)
    memory = None
    # Журнал прогона даёт и язык цели, и глоссарий: аудит сверяет дословные блоки
    # с теми же именами, по которым перевод их принял.
    run = read_run_log(args.source, cfg.target_lang)
    target_lang = run.get("target_lang") or cfg.target_lang
    keep = ()
    terms = None
    if not args.no_glossary:
        glossary = load_pair_glossary(
            cfg.source_lang, target_lang, args.glossary or run.get("glossary")
        )
        keep = tuple(glossary.keep) if glossary else ()
        terms = glossary.terms if glossary else None
        memory_path = (
            Path(args.memory)
            if args.memory
            else memory_file(args.source, target_lang)
        )
        if memory_path.exists():
            memory = load_book_memory(
                memory_path,
                args.source,
                progress=print,
                source_lang=cfg.source_lang,
                target_lang=target_lang,
            )
            if memory:
                print(
                    f"Память книги: {memory_path} "
                    f"(персонажей: {len(memory.characters)}, терминов: {len(memory.terms)})"
                )
        elif args.memory:
            print(f"Ошибка: файл памяти не найден: {memory_path}", file=sys.stderr)
            return 1

    report = audit_books(
        args.source,
        args.output,
        memory=memory,
        chapter_limit=args.chapters,
        keep=keep,
        terms=terms,
    )
    if args.semantic:
        client = _llm_client(
            cfg,
            args.semantic_model,
            parallel=args.semantic_workers,
            think=False,
            temperature=0.0,
        )
        result = scan_semantic(
            args.source,
            args.output,
            client,
            chapter_limit=args.chapters,
            workers=max(1, cfg.parallel),
            source_lang=cfg.source_lang,
            target_lang=target_lang,
            progress=lambda done, total: print(f"\r  судья: {done}/{total}", end="", flush=True),
        )
        report.findings.extend(result.findings)
        report.semantic = result.as_dict()
        print()
        print(
            f"Смысл: {cfg.source_lang}→{target_lang}, ответов {result.answered}/"
            f"{result.checked}, подозрительных {len(result.findings)}, "
            f"без ответа {result.unknown}, ошибок запросов {result.errors} "
            f"({result.seconds / 60:.1f} мин)"
        )
        if not result.complete:
            print(
                f"Внимание: судья не ответил на {result.checked - result.answered} пар — "
                "смысловая проверка неполная и пропущенный брак не показан.",
                file=sys.stderr,
            )
    print(format_audit_report(report, args.max_examples))
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Отчёт: {path}")
    if report.errors:
        return 1
    # Неполный прогон судьи — отказ проверки, а не чистая книга: без этого кода
    # аудит, где каждая пара упала по таймауту, возвращает успех и ноль замечаний.
    if report.semantic and not report.semantic["complete"]:
        return 1
    if args.strict and report.warnings:
        return 1
    return 0


def _stderr(message: str) -> None:
    print(message, file=sys.stderr)


def run_fix(
    source: Path,
    output: Path | None,
    report_path: Path | None,
    cfg: Config,
    *,
    model: str | None = None,
    think: bool | None = None,
    dry_run: bool = False,
    trust_addressing: bool = False,
    memory: Path | None = None,
    glossary: str | None = None,
    severity: str = "error",
    kinds: str | None = None,
    chapters: int | None = None,
    max_examples: int = 3,
    db: Path | None = None,
    audit_json: Path | None = None,
    num_ctx: int | None = None,
    parallel: int | None = None,
    client: LlamaClient | None = None,
    should_stop: Callable[[], bool] | None = None,
    progress=print,
    error=_stderr,
) -> int:
    """Правка по отчёту аудита — один слой на CLI и студию.

    Студия передаёт готовый `client`: её сервер уже поднят под ту же модель,
    и остановка ради дочернего `translator fix` стоила бы холодного старта
    на каждый auto-fix. CLI создаёт клиента сам (client=None).
    """
    document = load_document(source)
    if not document.chapters:
        error("Ошибка: в книге не найдено текстовых глав")
        return 1

    # Журнал берётся по ключу книги; старое имя без формата и языка подходит только
    # если в нём записан этот же файл. Иначе правка по чужому журналу ушла бы
    # переводить соседнюю книгу с тем же именем.
    run = read_run_log(source, cfg.target_lang)
    cfg.source_lang = run.get("source_lang") or cfg.source_lang
    cfg.target_lang = run.get("target_lang") or cfg.target_lang
    if model:
        cfg.model = model
    elif run.get("model") and run["model"] in cfg.models:
        # Журналы прежних прогонов хранят теги Ollama («translategemma:27b») — это данные
        # из прошлого движка, профиля llama.cpp в реестре под таким именем нет.
        cfg.model = run["model"]

    if think is None and "think" in run:
        think = run["think"]

    output = output or Path(run.get("output") or output_path(source, cfg.target_lang))
    if not output.exists():
        error(f"Ошибка: нет переведённого файла: {output}")
        return 1
    if same_file(output, source):
        error("Ошибка: файл перевода совпадает с исходником")
        return 1
    base = load_document(output)
    if len(base.chapters) != len(document.chapters):
        error(
            f"Ошибка: число глав в переводе не совпадает: "
            f"{len(document.chapters)} → {len(base.chapters)}"
        )
        return 1
    for index, (source_chapter, base_chapter) in enumerate(zip(document.chapters, base.chapters)):
        if len(source_chapter.elements) != len(base_chapter.elements):
            error(
                f"Ошибка: гл. {index + 1}: блоков {len(source_chapter.elements)} → "
                f"{len(base_chapter.elements)}"
            )
            return 1

    memory_path = (
        memory
        if memory
        else Path(run["memory"]) if run.get("memory") else memory_file(document.path, cfg.target_lang)
    )
    memory = None
    if memory_path.exists():
        memory = load_book_memory(
            memory_path,
            document.path,
            progress=progress,
            source_lang=cfg.source_lang,
            target_lang=cfg.target_lang,
        )
        if memory:
            progress(
                f"Память книги: {memory_path} "
                f"(персонажей: {len(memory.characters)}, терминов: {len(memory.terms)})"
            )
    elif memory:
        error(f"Ошибка: файл памяти не найден: {memory_path}")
        return 1

    if glossary is not None:
        glossary_resolved = glossary
    else:
        # Прогон без глоссария пишет null; это не повод игнорировать файл,
        # который появился после перевода.
        glossary_resolved = run.get("glossary") or _resolve_glossary_path(
            None, cfg.source_lang, cfg.target_lang
        )
    glossary = load_glossary(glossary_resolved)
    if glossary:
        progress(
            f"Глоссарий: {glossary_resolved} "
            f"(терминов: {len(glossary.terms)}, имён: {len(glossary.keep)})"
        )

    if report_path:
        report = load_report(report_path)
        findings = report.findings
        progress(f"Замечания: {report_path}")
        # Отчёт живёт в файле, книга — в другом файле: без суммы блоков не понять,
        # та ли это редакция. Правка по устаревшему JSON переписала бы чужой абзац.
        if not trust_addressing:
            reason = report_mismatch(report, file_sha256(source), file_sha256(output))
            if reason:
                error(
                    f"Ошибка: отчёт {report_path} снят с другой версии книги: {reason}. "
                    "Сделайте аудит заново или передайте --trust-addressing."
                )
                return 1
    else:
        audit = audit_books(
            source,
            output,
            memory=memory,
            chapter_limit=chapters,
            keep=tuple(glossary.keep) if glossary else (),
            terms=glossary.terms if glossary else None,
        )
        findings = [asdict(finding) for finding in audit.findings]
        report_path = audit_json or audit_report_path(source, cfg.target_lang)
        write_json(report_path, audit.to_dict())
        progress(format_audit_report(audit, max_examples))
        progress(f"Отчёт: {report_path}")

    selected = select_findings(findings, severity=severity, kinds=kinds)
    variants = sum(1 for finding in findings if finding.get("kind") == VARIANT_KIND)
    if variants:
        progress(
            f"  Правка не трогает {variants} замечаний «названо иначе»: блок переведён, "
            "память даёт одному персонажу два написания"
        )
    if chapters:
        selected = [
            finding
            for finding in selected
            if 0 <= int(finding.get("chapter", -1)) < chapters
        ]
    targets, skipped = collect_sources(
        document.chapters, selected, require_snippet=not trust_addressing
    )
    progress()
    progress(f"К исправлению: {len(targets)} блоков (замечаний: {len(selected)})")
    for finding in selected[:max_examples]:
        chapter = int(finding.get("chapter", -1))
        block = int(finding.get("block", -1))
        location = f"гл. {chapter + 1}" + (f", абзац {block + 1}" if block >= 0 else "")
        progress(f"  {location}: {finding.get('kind')} — {finding.get('detail')}")
    if len(selected) > max_examples:
        progress(f"  … ещё {len(selected) - max_examples}")
    if len(targets) < len(selected):
        reasons = "; ".join(f"{count} — {reason}" for reason, count in skipped.items())
        progress(
            f"  Внимание: {len(selected) - len(targets)} замечаний не привязались к блокам"
            + (f" ({reasons})" if reasons else "")
            + "; правка их не тронет"
        )
    if not targets:
        progress("Исправлять нечего.")
        return 0
    if dry_run:
        progress("dry-run: память переводов не менялась")
        return 0

    def block_text(chapter: int, block: int) -> str:
        # Chapter.texts() хранит исходные шаблоны; после apply читаем сам узел.
        # Только через loader: у DOCX-узла нет BeautifulSoup-ового get_text, и
        # правка DOCX падала на AttributeError ещё до запроса модели.
        element = base.chapters[chapter].elements[block]
        return " ".join(element_text(element).split())

    before_texts = {
        (target.chapter, target.block): block_text(target.chapter, target.block)
        for target in targets
    }

    tm_path = resolve_path(db) if db else resolve_path(run.get("tm") or cfg.tm_path)
    tm = TranslationMemory(tm_path, model=cfg.model)
    progress(f"Память переводов: {tm_path} (записей: {tm.count()})")

    chapters_for_fix = document.chapters[:chapters] if chapters else document.chapters
    missing = sum(
        1
        for chapter in chapters_for_fix
        for text in chapter.texts()
        if not tm.get(text, cfg.source_lang, cfg.target_lang)
    )
    if missing:
        progress(f"Вне памяти переводов: {missing} сегментов — они будут переведены заново")

    if client is None:
        try:
            # CLI поднимает сервер сам. Модель правка берёт из журнала прогона —
            # слоты и ctx обязаны прийти из профиля именно этой модели, а не из
            # глобальных значений конфига.
            client = _llm_client(
                cfg,
                cfg.model,
                num_ctx=num_ctx,
                parallel=parallel,
                think=think,
            )
        except LlamaError as exc:
            error(f"Ошибка: {exc}")
            tm.close()
            return 1

    unique_texts = {target.text for target in targets}
    deleted = 0
    for text in unique_texts:
        deleted += tm.delete(text, cfg.source_lang, cfg.target_lang)
    tm.commit()
    progress(
        f"Инвалидировано записей: {deleted} "
        f"(блоков: {len(targets)}, уникальных текстов: {len(unique_texts)})"
    )

    issue_log = IssueLog(fix_issues_log_path(source, cfg.target_lang), document.chapters, progress=progress)
    started = now_iso()
    stats, chapter_targets = translate_chapters(
        document.chapters,
        cfg,
        client=client,
        tm=tm,
        glossary=glossary,
        memory=memory,
        limit_chapters=chapters,
        progress=progress,
        on_issue=issue_log,
        should_stop=should_stop,
    )
    # Меняем только блоки из выбранных замечаний: остальные узлы готовой книги
    # могли быть поправлены вручную, и перезапись из TM их бы потеряла.
    selected_blocks = {(target.chapter, target.block) for target in targets}
    rejected: list[list[int]] = []
    for index, translations in enumerate(chapter_targets):
        source_chapter = document.chapters[index]
        base_chapter = base.chapters[index]
        source_texts = source_chapter.texts()
        for block, translated in enumerate(translations):
            if (index, block) not in selected_blocks:
                continue
            source_text = source_texts[block]
            previous = before_texts.get((index, block), "")
            # Отклонённый кандидат — это не перевод, а исходник (модель
            # ошиблась или валидатор отверг ответ). Вписать его значит поменять
            # готовый русский абзац английским: предупреждение превращается в
            # ошибку. Оставляем прежний текст и возвращаем его же в TM — правка
            # тогда ничего не теряет и на следующем прогоне не спрашивает модель.
            if not translated.strip() or (
                same_translation(source_text, translated)
                and not same_translation(source_text, previous)
            ):
                rejected.append([index, block])
                if previous.strip() and previous != translated:
                    tm.put(source_text, previous, cfg.source_lang, cfg.target_lang)
                continue
            # Шаблон из исходника: в base разметка уже могла быть потеряна,
            # и тамошний шаблон её не восстановит.
            base_chapter.replace_block(
                block, translated, source_chapter.templates[block]
            )
    tm.commit()
    base.save(output)
    _report(stats, output, dry_run=False, progress=progress)
    if rejected:
        progress(
            f"Отклонено кандидатов: {len(rejected)} — блоки остались с прежним текстом"
        )

    unchanged_blocks = sorted(
        [chapter, block]
        for (chapter, block), text in before_texts.items()
        if block_text(chapter, block) == text
    )
    if unchanged_blocks:
        progress(
            f"Модель вернула прежний текст в {len(unchanged_blocks)} "
            f"из {len(before_texts)} блоков"
        )
    record = {
        "time": now_iso(),
        "started": started,
        # Книга в самой записи: без `source` журнал правок нельзя ни проверить на
        # принадлежность, ни прочитать после переезда файлов.
        "source": str(source),
        "output": str(output),
        "target_lang": cfg.target_lang,
        "report": str(report_path),
        "severity": severity,
        "kinds": kinds,
        "findings": len(selected),
        "blocks": len(targets),
        "deleted": deleted,
        "translated": stats.translated,
        "cached": stats.cached,
        "failed": stats.failed,
        "seconds": round(stats.seconds, 1),
        "issues": len(stats.issues),
        "changed": len(before_texts) - len(unchanged_blocks),
        "unchanged_blocks": unchanged_blocks,
        "rejected": len(rejected),
        "rejected_blocks": sorted(rejected),
    }
    fixes_path = append_jsonl(fixes_log_path(source, cfg.target_lang), record)
    progress(f"Журнал правок: {fixes_path}")
    tm.close()
    return 0


def _cmd_fix(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(load_config(Path(args.config) if args.config else None), args)
    return run_fix(
        Path(args.source),
        Path(args.output) if args.output else None,
        Path(args.report) if args.report else None,
        cfg,
        model=args.model,
        think=True if args.think else False if args.no_think else None,
        dry_run=args.dry_run,
        trust_addressing=args.trust_addressing,
        memory=Path(args.memory) if args.memory else None,
        glossary=args.glossary,
        severity=args.severity,
        kinds=args.kinds,
        chapters=args.chapters,
        max_examples=args.max_examples,
        db=Path(args.db) if args.db else None,
        audit_json=Path(args.audit_json) if args.audit_json else None,
        num_ctx=args.num_ctx,
        parallel=args.parallel,
    )


def _human_size(path: Path) -> str:
    """Размер по-человечески: гигабайтные GGUF в байтах не прочитать."""
    try:
        size = float(path.stat().st_size)
    except OSError:
        return "нет файла"
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if size < 1024 or unit == "ТБ":
            return f"{size:.0f} {unit}" if unit == "Б" else f"{size:.1f} {unit}"
        size /= 1024
    return ""


def _profile_dict(cfg: Config, name: str) -> dict:
    profile = cfg.models.get(name)
    return profile if isinstance(profile, dict) else {}


def _profile_value(profile: dict, key: str) -> Path | None:
    """Ключ профиля (file/template/draft) как абсолютный путь; пустого значения нет."""
    value = str(profile.get(key) or "").strip()
    return resolve_path(value) if value else None


def _profile_report(cfg: Config, name: str, *, required: bool = True) -> tuple[str, list[str]]:
    """Строка про профиль и проблемы вида «models.<имя>.<ключ> — что не так».

    `required=False` — профиль запасной: отсутствующий файл не проблема, а факт.
    Иначе `check` краснел бы на машине, куда ступень под её карту не качают.
    """
    profile = cfg.models.get(name)
    if not isinstance(profile, dict):
        return (
            f"{name} — вместо профиля {type(profile).__name__}",
            [] if not required else [f"models.{name} — должен быть списком ключей (file, ctx, parallel)"],
        )
    problems: list[str] = []
    bits: list[str] = []
    spare = "" if required else " (не обязателен)"
    gguf = _profile_value(profile, "file")
    if gguf is None:
        bits.append("GGUF не задан" + spare)
        if required:
            problems.append(f"models.{name}.file — не задан путь к GGUF")
    elif gguf.is_file():
        if weights.is_serveable(gguf, "gguf"):
            bits.append(f"{gguf.name} ({_human_size(gguf)})")
        else:
            bits.append(f"{gguf.name} — не GGUF" + spare)
            if required:
                problems.append(f"models.{name}.file — файл без заголовка GGUF (обрыв закачки?): {gguf}")
    else:
        bits.append("GGUF не найден" + spare)
        if required:
            problems.append(f"models.{name}.file — нет файла {gguf}")
    for key, label in (("template", "шаблон"), ("draft", "draft")):
        path = _profile_value(profile, key)
        if path is None:
            bits.append(f"{label}: нет")
        elif path.is_file():
            if key == "draft" and not weights.is_serveable(path, "gguf"):
                bits.append(f"{label} — не GGUF" + spare)
                if required:
                    problems.append(
                        f"models.{name}.{key} — файл без заголовка GGUF (обрыв закачки?): {path}"
                    )
            else:
                bits.append(f"{label} {_human_size(path)}")
        else:
            bits.append(f"{label} не найден" + spare)
            if required:
                problems.append(f"models.{name}.{key} — нет файла {path}")
    try:
        # Режимы сервинга читаем тем же кодом, которым их получает команда запуска
        # llama-server: профиль важнее общих num_ctx/parallel (инвариант 16).
        spec = server_spec(cfg, name)
        bits.append(f"ctx {spec.ctx}×{spec.parallel}")
    except (TypeError, ValueError) as exc:
        bits.append("ctx/parallel неверные")
        # Сообщение уже с префиксом models.<имя>.<ключ>: резолвер профилей называет
        # место ошибки, дублировать его незачем.
        problems.append(str(exc))
    # Показываем только то, что профиль задал сам: дефолты на каждом профиле — шум,
    # а молча применённый ключ и есть причина «я поменял, а прогоны не изменились».
    tuned = [f"{key}: {profile[key]}" for key in SERVED_KEYS if key in profile]
    if profile.get("extra_args"):
        tuned.append("extra_args: " + " ".join(profile["extra_args"]))
    if tuned:
        bits.append("сервер — " + ", ".join(tuned))
    return f"{name} — " + ", ".join(bits), problems


def _profile_roles(cfg: Config, name: str) -> list[str]:
    """Чем служит профиль: модель перевода, классификатор глоссария."""
    roles = []
    if cfg.model == name:
        roles.append("перевод")
    if cfg.glossary_model == name:
        roles.append("глоссарий")
    return roles


def _holds_profile(live: dict, name: str, gguf: Path | None) -> bool:
    """Держит ли живой сервер этот профиль: сверяем алиас, а путь — на всякий случай."""
    if live.get("state") == "down":
        return False
    if str(live.get("alias") or "") == name:
        return True
    loaded = str(live.get("file") or "")
    return bool(loaded and gguf and os.path.normcase(str(gguf)) == os.path.normcase(loaded))


def _live_server(cfg: Config) -> dict:
    """Что отвечает на llama_port, если отвечает. Процесс не поднимаем: проверка
    обязана работать и при занятом GPU."""
    client = LlamaClient(base_url=cfg.llama_url)
    state = client.health()
    if state == "down":
        return {"state": "down", "alias": "", "file": "", "server": None}
    info = {"state": state, "alias": "", "file": "", "server": None}
    try:
        props = client.props()
    except LlamaError:
        return info
    if "error" in props:
        # Во время загрузки GGUF сервер отвечает ошибкой и на /props: сравнивать
        # нечего, но порт занят — это видно по state.
        return info
    server = live_from_props(props)
    info["alias"] = server.alias
    info["file"] = server.file
    info["server"] = server
    return info


def _adoption_problem(cfg: Config, name: str, live: dict) -> str | None:
    """Сможет ли перевод работать с сервером на порту, не поднимая свой.

    Занятый порт — ещё не проблема: менеджер подхватывает живой сервер. Проверка
    обязана брать то же правило, что и `ServerManager.ensure`, иначе `check`
    обещает подхват, которого при запуске не случится.
    """
    server = live.get("server")
    try:
        spec = server_spec(cfg, name)
    except ValueError as exc:
        return str(exc)
    return adoption_problem(server, spec)


def _print_live_server(cfg: Config, live: dict) -> None:
    if live["state"] == "down":
        print(f"Сервер: {cfg.llama_url} — не запущен (программа поднимет его сама)")
        return
    ready = "модель готова" if live["state"] == "ok" else "модель ещё грузится"
    loaded = live["alias"] or Path(live["file"]).name or "не определена (на порту не llama-server?)"
    print(f"Сервер: {cfg.llama_url} — отвечает, {ready}: {loaded}")


def _cmd_check(args: argparse.Namespace) -> int:
    """Проверить окружение, не запуская llama-server: конфиг, файлы, диск, порт."""
    config_path = Path(args.config) if args.config else DEFAULT_CONFIG
    problems: list[str] = []
    if sys.version_info >= (3, 11):
        print(f"Python: {support.python_line()} — годится")
    else:
        print(f"Python: {support.python_line()} — нужен 3.11 или новее", file=sys.stderr)
        problems.append(f"python — нужен 3.11+, сейчас {support.python_line()}")
    try:
        cfg = load_config(config_path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Конфиг: {config_path} — НЕ читается: {exc}", file=sys.stderr)
        return 1
    print(f"Конфиг: {config_path} — читается, профилей моделей: {len(cfg.models)}")
    binary = resolve_path(cfg.llama_bin)
    if binary.is_file():
        print(f"llama-server: {binary} — есть ({_human_size(binary)})")
        if not weights.is_serveable(binary, "binary"):
            print("  файл не начинается с MZ — это не exe: обрыв закачки или чужой файл", file=sys.stderr)
            problems.append(f"llama_bin — {binary} не похож на exe (нет MZ)")
    else:
        print(f"llama-server: {binary} — НЕ найден", file=sys.stderr)
        problems.append("llama_bin — не найден бинарник llama-server")

    if cfg.models:
        print("Профили моделей:")
        required = set(used_models(cfg))
        for name in sorted(cfg.models):
            line, profile_problems = _profile_report(cfg, name, required=name in required)
            problems.extend(profile_problems)
            roles = _profile_roles(cfg, name)
            marker = f"  <- {', '.join(roles)}" if roles else ""
            print(f"  {line}{marker}")
    else:
        print("Профили моделей: реестр models пуст", file=sys.stderr)
        problems.append("models — нет ни одного профиля с file")

    for key in ("model", "glossary_model"):
        name = str(getattr(cfg, key, "") or "")
        if name and cfg.models and name not in cfg.models:
            print(f"{key}: {name} — такого профиля нет в models", file=sys.stderr)
            problems.append(f"{key} — профиля '{name}' нет в models")

    # Перевод поднимает сервер по профилю модели: слоты и ctx задаёт профиль, а
    # глобальные parallel/num_ctx — лишь фолбэк для профилей без этих ключей
    # (инвариант 16). ctx считается на слот, поэтому произведение — это и есть
    # запрошенный KV-резерв: три слота по 8192 в 24 ГБ не влезают.
    active = _profile_dict(cfg, cfg.model)
    try:
        spec = server_spec(cfg, cfg.model)
        ctx = int(spec.ctx)
        slots = int(spec.parallel)
    except (TypeError, ValueError):
        ctx = slots = 0
    if ctx and slots:
        capped = bool(active.get("ctx") or active.get("parallel"))
        origin = "профиль" if capped else "глобальные num_ctx/parallel — профиль их не задаёт"
        print(f"Перевод: '{cfg.model}' — {slots} × ctx {ctx} (всего {ctx * slots}), источник: {origin}")
        if ctx * slots > VRAM_CTX_LIMIT:
            print(
                f"Внимание: сервер попросит {ctx * slots} токенов контекста — на 24 ГБ "
                f"KV-память вытеснит слои на CPU; задайте models.{cfg.model}.ctx/parallel"
            )

    tm_path = resolve_path(cfg.tm_path)
    folder = tm_path.parent
    if tm_path.exists():
        writable = os.access(tm_path, os.W_OK)
        detail = _human_size(tm_path)
    else:
        writable = folder.is_dir() and os.access(folder, os.W_OK)
        detail = "файла ещё нет — создастся при первом переводе"
    print(f"Память переводов: {tm_path} — {'пишется' if writable else 'НЕдоступна для записи'} ({detail})")
    if not writable:
        problems.append(f"tm_path — нет доступа на запись к {tm_path}")

    live = _live_server(cfg)
    _print_live_server(cfg, live)
    if live["state"] != "down" and cfg.model in cfg.models:
        gguf = _profile_value(_profile_dict(cfg, cfg.model), "file")
        if _holds_profile(live, cfg.model, gguf):
            if live.get("server") is None:
                # `/props` молчит: модель ещё грузится или на порту не llama-server.
                # Обещать подхват рано, но и проблемой это считать нельзя.
                print(
                    "Порт занят сервером с нужной моделью — перевод подхватит его, "
                    "если совпадут chat-шаблон и ёмкость"
                )
            else:
                problem = _adoption_problem(cfg, cfg.model, live)
                if problem is None:
                    print(
                        "Порт занят сервером с нужной моделью — перевод подхватит его, "
                        "не перезапуская: студия и дочерние задачи работают с ним сами"
                    )
                else:
                    print(
                        f"Внимание: на порту модель нужного профиля, но сервер ей не "
                        f"годится: {problem}",
                        file=sys.stderr,
                    )
                    problems.append(
                        f"llama_port — {problem}: остановите сервер "
                        f"(scripts\\llama-stop.cmd) или закройте студию"
                    )
        elif live.get("server") is None and live["state"] == "loading":
            # GGUF грузится: `/props` отвечает ошибкой, и опознавать модель рано.
            # Это не блокировка — `ensure` ждёт окончания загрузки и решает по факту.
            print(
                "Порт занят llama-server, который грузит модель: после загрузки "
                "перевод сверит профиль — под тот же заработает на нём, под другой "
                "попросит освободить порт"
            )
        else:
            who = live["alias"] or (Path(live["file"]).name if live["file"] else "модель не опознана")
            print(
                f"Внимание: на порту чужой llama-server ({who}) — отдельный запуск перевода "
                f"не поднимет свой сервер, пока тот жив",
                file=sys.stderr,
            )
            problems.append(
                f"llama_port — чужой сервер держит не '{cfg.model}': остановите его "
                f"(scripts\\llama-stop.cmd) или закройте студию"
            )

    if problems:
        print()
        print(f"Проблемы: {len(problems)}", file=sys.stderr)
        for item in problems:
            print(f"  {item}", file=sys.stderr)
        command = _weights_command(cfg)
        if command:
            print(f"Добрать недостающее: {command}", file=sys.stderr)
        return 1
    print("Всё на месте — можно переводить")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    """Профили из конфига: что где лежит и кто из них уже на ходу."""
    config_path = Path(args.config) if args.config else DEFAULT_CONFIG
    cfg = load_config(config_path)
    live = _live_server(cfg)
    _print_live_server(cfg, live)
    if not cfg.models:
        print("Профилей нет: заполните models в configs/default.yaml", file=sys.stderr)
        return 1
    print(f"Профили моделей ({config_path.name}):")
    required = set(used_models(cfg))
    for name in sorted(cfg.models):
        gguf = _profile_value(_profile_dict(cfg, name), "file")
        line, _ = _profile_report(cfg, name, required=name in required)
        roles = _profile_roles(cfg, name)
        if _holds_profile(live, name, gguf):
            roles.append("на сервере")
        print(f"  {line}" + (f"   <- {', '.join(roles)}" if roles else ""))
    command = _weights_command(cfg)
    if command:
        print(f"Файлов не хватает — скачать: {command}")
    return 0


def _missing_weights(cfg: Config) -> list[str]:
    """Имена для `translator weights`: недостающие или битые файлы рабочих профилей и бинарник.

    Запасные профили реестра недостающими не считаем: ступени из README лежат в
    конфиге для любой карты, и качать их все — гигабайты впустую.
    """
    names: list[str] = []
    for name in used_models(cfg):
        if _profile_missing(cfg, name):
            names.append(name)
    if not weights.is_serveable(resolve_path(cfg.llama_bin), "binary"):
        names.append("llama-server")
    return names


def _profile_missing(cfg: Config, name: str) -> bool:
    """Хотя бы один файл профиля отсутствует или не похож на GGUF (обрыв закачки)."""
    if name not in (cfg.models or {}):
        return False
    profile = _profile_dict(cfg, name)
    for key in ("file", "draft"):
        path = _profile_value(profile, key)
        if path is not None and not weights.is_serveable(path, "gguf"):
            return True
    return False


def _template_missing(cfg: Config, name: str) -> Path | None:
    """Объявленный шаблон профиля, файла по которому нет; иначе None."""
    if name not in (cfg.models or {}):
        return None
    path = _profile_value(_profile_dict(cfg, name), "template")
    return path if path is not None and not path.is_file() else None


def _weights_command(cfg: Config) -> str:
    missing = _missing_weights(cfg)
    return f"translator weights {' '.join(missing)}" if missing else ""


def _cmd_weights(args: argparse.Namespace) -> int:
    """Скачать то, на что ссылается конфиг: GGUF профилей и бинарник llama-server.

    Качается только недостающее: файл по пути из конфига, похожий на своё назначение
    (заголовок GGUF/MZ), не трогаем. Обрыв — место занято, а заголовка нет —
    перекачивается, хотя формально файл «лежит».
    """
    config_path = Path(args.config) if args.config else DEFAULT_CONFIG
    cfg = load_config(config_path)
    names = list(args.names or [])
    try:
        # `--list` показывает весь реестр, закачка без имён берёт только рабочие профили.
        items = weights.collect(
            cfg,
            names=names or None,
            dir_override=args.dir,
            variant=args.variant,
            every=args.list,
        )
    except weights.WeightsError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    if not items:
        available = ", ".join(sorted(cfg.models or {}) + ["llama-server"])
        print(f"Скачивать нечего. Доступны: {available}", file=sys.stderr)
        return 1

    folder = resolve_path(args.dir or cfg.models_dir)
    if args.list:
        print(f"Папка выгрузки: {folder}")
        for item in items:
            if item.usable:
                state = "на диске"
            elif item.exists:
                state = "битый (обрыв закачки?)"
            else:
                state = "нет"
            where = item.current if item.exists else item.target
            print(f"  {item.label} ({item.kind}) — {state}: {where}")
            print(f"    источник: {item.url}")
        return 0

    log_path = reports_dir() / "weights.log"
    failed: list[str] = []
    for item in items:
        label = item.label
        if item.usable and not args.force:
            print(f"  {label}: уже есть — {item.current}")
            continue
        if args.force and item.exists:
            # Скачивать заново имело бы смысл только поверх того файла, который
            # конфиг действительно использует, а не в свободную папку выгрузки.
            item.target = item.current
            if item.kind == "gguf":
                item.artifact = item.current
        try:
            weights.download(item, log_path=log_path)
            if item.kind == "binary":
                weights.unpack_binary(item)
            changed = weights.rewrite_config(config_path, item)
            note = f"; в конфиге: {changed}" if changed else ""
            print(f"  {label}: готов — {item.target}{note}")
        except (weights.WeightsError, OSError, zipfile.BadZipFile) as exc:
            print(f"  {label}: {exc}", file=sys.stderr)
            failed.append(label)

    if failed:
        print(f"Не скачано: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Разобрать машину и предложить профиль под неё. Ничего не качает и не правит.

    Единственный источник данных о VRAM — ключ `vram` в профиле конфига, поэтому
    подбор работает и для новой модели: добавили профиль с измеренным пиком —
    анализатор сразу видит ступень.
    """
    config_path = Path(args.config) if args.config else DEFAULT_CONFIG
    try:
        cfg = load_config(config_path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Конфиг: {config_path} — НЕ читается: {exc}", file=sys.stderr)
        return 1

    machine = system.read_machine()
    print("Машина:")
    for line in system.machine_lines(machine):
        print(f"  {line}")

    if not cfg.models:
        print("\nРеестр models пуст — подбирать нечего", file=sys.stderr)
        return 1

    suggestion = system.suggest(cfg, machine)
    print("\nВеса (пик VRAM из профиля против полного объёма карты):")
    for fit in suggestion["fits"]:
        role = f"  <- {fit.role}" if fit.role else ""
        verdict = "влезает" if fit.fits else "не влезает"
        print(f"  {fit.name}: {verdict} — {fit.note}{role}")

    if suggestion["warnings"]:
        print("\nЧто поправить в конфиге:")
        for item in suggestion["warnings"]:
            print(f"  {item}")

    translation = suggestion["translation"]
    print()
    if translation is None:
        print("Ни одна ступень не подходит: или карта мала, или в профилях нет ключа vram.")
        print("Сравните с таблицей ступеней в README и заполните vram измеренным пиком.")
        return 1

    wanted = [name for name in dict.fromkeys((translation, suggestion["glossary"])) if name]
    print(f"Перевод: {translation}; глоссарий: {suggestion['glossary'] or 'не определён'}")
    unconfigured = [
        name for name in wanted if _profile_value(_profile_dict(cfg, name), "file") is None
    ]
    if unconfigured:
        for name in unconfigured:
            print(f"  {name} — не задан file: путь к GGUF вписывается в конфиг руками", file=sys.stderr)
        print("У профиля без file качать нечего — заполните models.<имя>.file и повторите doctor.", file=sys.stderr)
        return 1
    templates = [path for name in wanted if (path := _template_missing(cfg, name))]
    if templates:
        for path in templates:
            print(f"  шаблон не найден: {path}", file=sys.stderr)
        print("Без шаблона llama-server не стартует: положите файл или уберите ключ template.", file=sys.stderr)
        return 1
    missing = [name for name in wanted if _profile_missing(cfg, name)]
    binary_missing = not weights.is_serveable(resolve_path(cfg.llama_bin), "binary")
    if not missing and not binary_missing:
        print("Всё нужное уже на диске — можно переводить.")
        return 0
    names = missing + (["llama-server"] if binary_missing else [])
    print(f"Качать: translator weights {' '.join(names)}")
    return 0


def _latest_run() -> dict:
    """Самый свежий журнал прогона: из него достаем команду, модель и статистику."""
    try:
        logs = sorted(
            reports_dir().glob("*.run.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return {}
    for path in logs:
        data = load_json(path)
        if data:
            return data
    return {}


def _run_command(run: dict) -> str:
    if not run:
        return ""
    parts = ["translator", str(run.get("command") or "translate")]
    source = run.get("source")
    if source:
        parts.append(Path(source).name)
    if run.get("target_lang"):
        parts += ["--to", str(run["target_lang"])]
    if run.get("model"):
        parts += ["--model", str(run["model"])]
    if run.get("limit_chapters"):
        parts += ["--limit-chapters", str(run["limit_chapters"])]
    return " ".join(parts)


def _run_note(run: dict) -> str:
    if not run:
        return "Журналов прогона нет — опишите проблему вручную в браузере."
    stats = run.get("stats") or {}
    labels = [
        ("сегментов", "segments"),
        ("отвечено моделью", "translated"),
        ("из памяти", "cached"),
        ("fallback", "fallbacks"),
        ("не переведено", "failed"),
        ("замечаний QA", "issues"),
    ]
    bits = [f"{label} {stats[key]}" for label, key in labels if stats.get(key) is not None]
    if stats.get("seconds") is not None:
        bits.append(f"времени {stats['seconds']} с")
    return f"Последний прогон: {run.get('started', '')} — {', '.join(bits)}."


def _run_issues(run: dict) -> str:
    """Хвост журнала замечаний. Текст книги туда не попадает — только главы, абзацы и формулировка."""
    path = run.get("issues_file")
    if not path:
        return ""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    rendered = []
    for line in lines[-support.DETAIL_LINES:]:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        rendered.append(
            f"гл. {int(record.get('chapter', 0)) + 1}, "
            f"абзац {int(record.get('block', 0)) + 1}: {record.get('message', '')}"
        )
    return "\n".join(rendered)


def _cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config) if args.config else None)
    run = _latest_run()
    error = (args.text or "").strip() or _run_note(run)
    command = (args.command_line or "").strip() or _run_command(run) or "translator (команда не записана)"
    book = args.book or run.get("source") or ""
    env = support.environment(cfg, model=str(run.get("model") or cfg.model))
    body = support.issue_body(
        command=command,
        error=error,
        detail=_run_issues(run),
        env=env,
        book=book,
    )
    url = support.issue_url(title=error.splitlines()[0][:80], body=body)
    print(url)
    if args.no_open:
        return 0
    if support.open_in_browser(url):
        print("Открыли браузер: проверьте текст и отправьте issue.")
    else:
        print("Браузер не открылся — скопируйте ссылку выше.", file=sys.stderr)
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
        if args.command == "memory":
            return _cmd_memory(args)
        if args.command == "index":
            return _cmd_index(args)
        if args.command == "glossary":
            return _cmd_glossary(args)
        if args.command == "audit":
            return _cmd_audit(args)
        if args.command == "fix":
            return _cmd_fix(args)
        if args.command == "doctor":
            return _cmd_doctor(args)
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "models":
            return _cmd_models(args)
        if args.command == "weights":
            return _cmd_weights(args)
        if args.command == "report":
            return _cmd_report(args)
    except (
        LlamaError,
        EpubException,
        zipfile.BadZipFile,
        OSError,
        sqlite3.Error,
        yaml.YAMLError,
        ValueError,
        weights.WeightsError,
    ) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        print(f"Сообщить об этом разработчику: {support.report_command(str(exc))}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2
