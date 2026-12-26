from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TestCase:
    id: str
    work: str
    translator: str
    en_epub: Path
    en_blocks: list[str]
    ru_blocks: list[str]
    groups: list[tuple[list[int], list[int]]]
    # Пара корпуса объявлена манифестом (по умолчанию en→ru): сравнивать chrF
    # эталона одной пары с прогоном, который конфиг ведёт по другой, нельзя.
    source_lang: str = "en"
    target_lang: str = "ru"

    @property
    def label(self) -> str:
        return f"{self.id} {self.work}"


def _read_blocks(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [block.strip() for block in text.split("\n\n") if block.strip()]


def _relative(indices, start: int, size: int, name: str) -> list[int]:
    shifted = []
    for index in indices:
        local = index - start
        if not 0 <= local < size:
            raise ValueError(f"{name}: индекс {index} вне диапазона [{start}, {start + size})")
        shifted.append(local)
    return shifted


def load_testbooks(directory: str | Path, only: list[str] | None = None) -> list[TestCase]:
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Нет манифеста эталонов: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    cases: list[TestCase] = []
    for item in manifest.get("tests", []):
        if only and item["id"] not in only:
            continue
        test_id = item["id"]
        en_blocks = _read_blocks(directory / f"{test_id}_EN.txt")
        ru_blocks = _read_blocks(directory / f"{test_id}_RU.txt")
        if len(en_blocks) != item["en_end_exclusive"] - item["en_start_index"]:
            raise ValueError(f"{test_id}: в EN.txt {len(en_blocks)} блоков, в манифесте другое число")
        if len(ru_blocks) != item["ru_end_exclusive"] - item["ru_start_index"]:
            raise ValueError(f"{test_id}: в RU.txt {len(ru_blocks)} блоков, в манифесте другое число")

        groups: list[tuple[list[int], list[int]]] = []
        en_seen: list[int] = []
        ru_seen: list[int] = []
        for number, (raw_en, raw_ru) in enumerate(item["alignment_groups"], 1):
            en = _relative(raw_en, item["en_start_index"], len(en_blocks), f"{test_id} EN/{number}")
            ru = _relative(raw_ru, item["ru_start_index"], len(ru_blocks), f"{test_id} RU/{number}")
            if not en or not ru:
                raise ValueError(f"{test_id}: пустая группа {number}")
            groups.append((en, ru))
            en_seen.extend(en)
            ru_seen.extend(ru)
        if en_seen != list(range(len(en_blocks))):
            raise ValueError(f"{test_id}: EN-группы не покрывают блоки по порядку")
        if ru_seen != list(range(len(ru_blocks))):
            raise ValueError(f"{test_id}: RU-группы не покрывают блоки по порядку")

        cases.append(
            TestCase(
                id=test_id,
                work=item["work"],
                translator=item["translator"],
                en_epub=directory / f"{test_id}_EN.epub",
                en_blocks=en_blocks,
                ru_blocks=ru_blocks,
                groups=groups,
                source_lang=str(item.get("source_lang") or manifest.get("source_lang") or "en").lower(),
                target_lang=str(item.get("target_lang") or manifest.get("target_lang") or "ru").lower(),
            )
        )

    if not cases:
        raise ValueError(f"В {directory} не найдено подходящих тестов")
    return cases
