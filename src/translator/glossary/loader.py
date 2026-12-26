from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..config import PROJECT_ROOT


@dataclass
class Glossary:
    terms: dict[str, str] = field(default_factory=dict)
    keep: list[str] = field(default_factory=list)

    def prompt_block(self, text: str) -> str:
        lowered = text.lower()
        lines: list[str] = []
        terms = {source: target for source, target in self.terms.items() if source.lower() in lowered}
        if terms:
            lines.append("Use these fixed translations:")
            lines.extend(f"- {source} → {target}" for source, target in terms.items())
        kept = [name for name in self.keep if name.lower() in lowered]
        if kept:
            lines.append("Do not translate these names: " + ", ".join(kept))
        return "\n".join(lines)


def default_glossary_path(source_lang: str, target_lang: str) -> Path | None:
    base = PROJECT_ROOT / "glossary"
    pair = base / f"names.{source_lang}-{target_lang}.yaml"
    if pair.exists():
        return pair
    if (source_lang, target_lang) == ("en", "ru"):
        # До появления языковых пар глоссарий назывался просто names.yaml.
        legacy = base / "names.yaml"
        if legacy.exists():
            return legacy
    return None


def load_glossary(path: str | Path | None) -> Glossary | None:
    if not path:
        return None
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    terms = {str(source): str(target) for source, target in (data.get("terms") or {}).items()}
    keep = [str(name) for name in (data.get("keep") or [])]
    if not terms and not keep:
        return None
    return Glossary(terms=terms, keep=keep)


def load_pair_glossary(
    source_lang: str, target_lang: str, path: str | Path | None = None
) -> Glossary | None:
    """Глоссарий пары языков: явный флаг, журнал прогона или общий файл.

    Аудиту нужны и имена (`keep`), и термины: перевод принял те и другие,
    и мерить его надо всем глоссарием. Явный путь обязан существовать —
    молча проверить книгу без глоссария значило бы вернуть замечания,
    которых в прогоне не было.
    """
    if path and not Path(path).exists():
        raise ValueError(f"Глоссарий не найден: {path}")
    resolved = Path(path) if path else default_glossary_path(source_lang, target_lang)
    return load_glossary(resolved)


def keep_names(
    source_lang: str, target_lang: str, path: str | Path | None = None
) -> tuple[str, ...]:
    """Имена, которые перевод обязан оставить дословно, или пустой список.

    Нужен и аудиту, и правке: перевод блок принял по глоссарию, а проверка без
    того же списка помечает имя «не переведено», и `fix` отправляет его модели
    снова.
    """
    glossary = load_pair_glossary(source_lang, target_lang, path)
    return tuple(glossary.keep) if glossary else ()
