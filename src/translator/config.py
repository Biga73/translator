from __future__ import annotations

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
    return Config(**data)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def model_profile(cfg: Config, name: str | None = None) -> dict:
    """Профиль модели из реестра; пустой профиль допустим — тогда только дефолты конфига."""
    name = name or cfg.model
    profile = cfg.models.get(name)
    if profile is None and cfg.models:
        known = ", ".join(sorted(cfg.models))
        raise ValueError(f"Неизвестная модель '{name}' в models. Профили: {known}")
    if not isinstance(profile or {}, dict):
        raise ValueError(f"Профиль модели '{name}' должен быть списком ключей, а не {type(profile).__name__}")
    return dict(profile or {})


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


def server_spec(cfg: Config, name: str | None = None, *, num_ctx: int | None = None, parallel: int | None = None) -> ServerSpec:
    """Собрать аргументы сервера под модель: профиль из конфига поверх общих значений."""
    name = name or cfg.model
    profile = model_profile(cfg, name)
    ctx = int(num_ctx or profile.get("ctx") or cfg.num_ctx)
    slots = int(parallel or profile.get("parallel") or cfg.parallel or 1)
    return ServerSpec(
        binary=str(resolve_path(cfg.llama_bin)),
        file=str(resolve_path(profile["file"])) if profile.get("file") else "",
        alias=name,
        port=int(cfg.llama_port),
        ctx=ctx,
        parallel=slots,
        draft=(str(resolve_path(profile["draft"])) if profile.get("draft") else None),
        template_file=(str(resolve_path(profile["template"])) if profile.get("template") else None),
        load_mode=str(profile.get("load_mode") or "mlock"),
    )
