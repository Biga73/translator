from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .llm.server import DEFAULT_PORT, ServerSpec

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass
class Config:
    # llama-server: бинарник, порт и реестр профилей моделей (GGUF лежат на диске).
    llama_bin: str = "F:/llama/bin/llama-server.exe"
    llama_port: int = DEFAULT_PORT
    models: dict = field(default_factory=dict)
    model: str = "translategemma-27b"
    glossary_model: str = "gemma4-31b"
    num_ctx: int = 4096
    temperature: float = 0.2
    max_chars: int = 3000
    max_blocks: int = 24
    parallel: int = 3
    timeout: float = 900.0
    source_lang: str = "en"
    target_lang: str = "ru"
    tm_path: str = "data/tm.sqlite3"
    # Куда `translator weights` кладёт скачанные файлы, и какой релиз llama.cpp берёт.
    models_dir: str = "data/models"
    llama_release: str = "b12974"

    @property
    def llama_url(self) -> str:
        return f"http://127.0.0.1:{self.llama_port}"


def load_config(path: Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    known = {f.name for f in fields(Config)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Неизвестные ключи в {path}: {', '.join(sorted(unknown))}")
    cfg = Config(**data)
    # Весь реестр, а не только рабочие профили: запасной профиль с опечаткой в
    # ключ живёт молча и всплывает в тот день, когда его выберут для ступени.
    cfg.models = {
        name: resolve_profile(name, profile) for name, profile in (cfg.models or {}).items()
    }
    return cfg


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


# Разрешённые ключи профиля и вид их значений. Реестр правится руками, а сервер
# собирается одним резолвером на все входы (CLI, студия, check, doctor, weights) —
# поэтому неизвестный ключ обязан упасть, а не быть молча проигнорированным.
PROFILE_KEYS = {
    "file": "path",
    "draft": "path",
    "template": "path",
    "source": "text",
    "draft_source": "text",
    "load_mode": "load_mode",
    "kv_type": "text",
    "flash_attn": "flash_attn",
    "gpu_layers": "gpu_layers",
    "extra_args": "args",
    "ctx": "positive",
    "parallel": "positive",
    "draft_n_max": "positive",
    "vram": "gib",
    # Откуда цифра vram: свободный текст, doctor показывает его рядом со сравнением,
    # чтобы оценка (замер на другой конфигурации) не выглядела подтверждённым пиком.
    "vram_note": "text",
    "think": "flag",
}
LOAD_MODES = ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio")
FLASH_ATTN_VALUES = ("on", "off", "auto")
# Ключи сверх ctx/parallel, которые доходят до команды запуска: их показывает
# `translator check`, чтобы применённая настройка была видна глазами.
SERVED_KEYS = ("draft_n_max", "kv_type", "flash_attn", "gpu_layers", "load_mode")


def _bad_key(name: str, key: str, detail: str) -> ValueError:
    return ValueError(f"models.{name}.{key} — {detail}")


def _number(raw):
    """Число из YAML, в том числе записанное строкой: «ctx: "8192"» — опечатка,
    но не катастрофа, а «ctx: много» — уже нет."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.strip())
        except ValueError:
            return None
    return None


def _profile_value(name: str, key: str, kind: str, raw):
    """Значение ключа профиля, приведённое к типу; кривое значение — ошибка, не тишина."""
    if kind in ("path", "text"):
        what = "нужен путь к файлу" if kind == "path" else "нужна непустая строка"
        if not isinstance(raw, str) or not raw.strip():
            raise _bad_key(name, key, f"{what}, а не {raw!r}")
        return raw.strip()
    if kind == "positive":
        value = _number(raw)
        if (
            value is None
            or isinstance(raw, bool)
            or not math.isfinite(value)
            or value < 1
            or value != int(value)
        ):
            raise _bad_key(name, key, f"нужно целое число ≥ 1, а не {raw!r}")
        return int(value)
    if kind == "gib":
        value = _number(raw)
        if value is None or isinstance(raw, bool) or not math.isfinite(value) or value <= 0:
            raise _bad_key(name, key, f"нужно конечное число ГиБ больше нуля, а не {raw!r}")
        return float(value)
    if kind == "flag":
        if not isinstance(raw, bool):
            raise _bad_key(name, key, f"нужно true или false, а не {raw!r}")
        return raw
    if kind == "args":
        if not isinstance(raw, list) or not all(isinstance(part, str) and part for part in raw):
            raise _bad_key(name, key, f"нужен список строк аргументов, а не {raw!r}")
        return list(raw)
    if kind == "load_mode":
        if not isinstance(raw, str) or raw not in LOAD_MODES:
            raise _bad_key(name, key, f"нужен один из {', '.join(LOAD_MODES)}, а не {raw!r}")
        return raw
    if kind == "flash_attn":
        if not isinstance(raw, str) or raw not in FLASH_ATTN_VALUES:
            raise _bad_key(name, key, f"нужен один из {', '.join(FLASH_ATTN_VALUES)}, а не {raw!r}")
        return raw
    # gpu_layers: llama.cpp принимает «all», «auto» или число слоёв.
    if isinstance(raw, str) and (raw.strip().isdigit() or raw.strip() in ("all", "auto")):
        return raw.strip()
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return str(raw)
    raise _bad_key(name, key, f"нужно «all», «auto» или число слоёв, а не {raw!r}")


def resolve_profile(name: str, profile) -> dict:
    """Профиль из YAML приведённый и проверенный; пустой профиль допустим."""
    if not isinstance(profile or {}, dict):
        raise ValueError(f"Профиль модели '{name}' должен быть списком ключей, а не {type(profile).__name__}")
    unknown = set(profile or {}) - set(PROFILE_KEYS)
    if unknown:
        raise ValueError(
            f"models.{name} — неизвестные ключи {', '.join(sorted(unknown))}; "
            f"поддерживаются: {', '.join(sorted(PROFILE_KEYS))}"
        )
    return {
        key: _profile_value(name, key, PROFILE_KEYS[key], raw)
        for key, raw in (profile or {}).items()
    }


def model_profile(cfg: Config, name: str | None = None) -> dict:
    """Профиль модели из реестра; пустой профиль допустим — тогда только дефолты конфига."""
    name = name or cfg.model
    profile = cfg.models.get(name)
    if profile is None and cfg.models:
        known = ", ".join(sorted(cfg.models))
        raise ValueError(f"Неизвестная модель '{name}' в models. Профили: {known}")
    return resolve_profile(name, profile)


def serving_record(spec: ServerSpec) -> dict:
    """Режим сервинга одним взглядом: имена файлов, а не пути (инвариант 17).

    Без этого журнала chrF и tok/s нельзя связать с командой запуска: профиль
    правится, и старые прогоны становятся несравнимыми.
    """
    return {
        "ctx": spec.ctx,
        "parallel": spec.parallel,
        "kv_type": spec.kv_type,
        "flash_attn": spec.flash_attn,
        "gpu_layers": spec.gpu_layers,
        "load_mode": spec.load_mode,
        "draft": Path(spec.draft).name if spec.draft else None,
        "draft_n_max": spec.draft_n_max if spec.draft else None,
        "template": Path(spec.template_file).name if spec.template_file else None,
        "extra_args": list(spec.extra_args),
    }


def note_adoption(record: dict, status: dict) -> dict:
    """Пометка в журнале: сервер поднят не этим процессом.

    `serving_record` описывает профиль, а подхваченный сервер мог быть запущен с
    другим KV-кэшем, flash-attn и без черновика — `/props` об этом молчит. Без
    пометки chrF и tok/s сравнивались бы с прогоном, которого не было; ёмкость
    берётся живая, потому что слоты и окно у чужого процесса свои.
    """
    if not status.get("adopted"):
        return record
    record["adopted"] = {
        "alias": status.get("alias") or "",
        "build": status.get("build") or "",
        "ctx": status.get("ctx"),
        # Ёмкость сервера, а не число нитей прогона: нитей всегда столько, сколько
        # запросил профиль.
        "slots": status.get("parallel"),
    }
    return record


def used_models(cfg: Config) -> list[str]:
    """Профили, без которых программа не работает: перевод и классификация глоссария.

    Остальные профили реестра запасные, их файлы не обязательны — поэтому `translator
    weights` без имён и `translator check` берут только это.
    """
    names: list[str] = []
    for name in (cfg.model, cfg.glossary_model):
        if name and name not in names:
            names.append(name)
    return names


_SERVER_DEFAULTS = {f.name: f.default for f in fields(ServerSpec)}


def server_spec(cfg: Config, name: str | None = None, *, num_ctx: int | None = None, parallel: int | None = None) -> ServerSpec:
    """Собрать аргументы сервера под модель: профиль из конфига поверх общих значений.

    Каждый ключ профиля, меняющий команду запуска, читается здесь — иначе «померить
    глубину спекуляции» превращается в прогон со старыми аргументами.
    """
    name = name or cfg.model
    profile = model_profile(cfg, name)
    # Явный ноль не должен проваливаться в fallback через `or`: «--ctx 0» — это
    # опечатка, а не «возьми из профиля». Домен тот же, что у ключей профиля:
    # целое ≥ 1, что бы ни было источником — флаг CLI, поле конфига или YAML.
    ctx = int(num_ctx) if num_ctx is not None else int(profile.get("ctx") or cfg.num_ctx)
    slots = int(parallel) if parallel is not None else int(profile.get("parallel") or cfg.parallel)
    if ctx < 1:
        raise ValueError(f"ctx должен быть целым числом ≥ 1, а не {ctx}")
    if slots < 1:
        raise ValueError(f"parallel должен быть целым числом ≥ 1, а не {slots}")
    return ServerSpec(
        binary=str(resolve_path(cfg.llama_bin)),
        file=str(resolve_path(profile["file"])) if profile.get("file") else "",
        alias=name,
        port=int(cfg.llama_port),
        ctx=ctx,
        parallel=slots,
        draft=(str(resolve_path(profile["draft"])) if profile.get("draft") else None),
        draft_n_max=int(profile.get("draft_n_max", _SERVER_DEFAULTS["draft_n_max"])),
        template_file=(str(resolve_path(profile["template"])) if profile.get("template") else None),
        kv_type=str(profile.get("kv_type", _SERVER_DEFAULTS["kv_type"])),
        load_mode=str(profile.get("load_mode", _SERVER_DEFAULTS["load_mode"])),
        flash_attn=str(profile.get("flash_attn", _SERVER_DEFAULTS["flash_attn"])),
        gpu_layers=str(profile.get("gpu_layers", _SERVER_DEFAULTS["gpu_layers"])),
        extra_args=list(profile.get("extra_args") or []),
    )
