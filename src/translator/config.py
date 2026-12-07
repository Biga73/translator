from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass
class Config:
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "translategemma:27b"
    glossary_model: str = "gemma4:31b"
    num_ctx: int = 8192
    temperature: float = 0.2
    max_chars: int = 3000
    max_blocks: int = 24
    parallel: int = 1
    timeout: float = 900.0
    source_lang: str = "en"
    target_lang: str = "ru"
    tm_path: str = "data/tm.sqlite3"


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
