from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..documents.epub import EpubDocument
from ..memory.book import BookMemory

MIN_RATIO = 0.4
MAX_RATIO = 3.0
MIN_LENGTH_FOR_RATIO = 40
MIN_LENGTH_FOR_UNTRANSLATED = 60
MIN_LATIN_RATIO = 0.4
MIN_LETTERS_FOR_LATIN = 20
MIN_LENGTH_FOR_DUPLICATE = 80
GLOSSARY_ROOT = 4

ENGLISH_WORDS = {
    "the", "and", "of", "to", "was", "were", "that", "this", "he", "she",
    "it", "they", "in", "on", "at", "had", "has", "have", "with", "for",
    "his", "her", "their", "you", "not", "but", "from", "said", "would",
}

WORD_RE = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*", re.UNICODE)
MARKER_RE = re.compile(r"⟦|⟧|\[\[\d+\]\]")
PROMPT_LEAK_RE = re.compile(
    r"память\s+(книги|переводов)|book\s+memory|must\s+be\s+followed",
    re.IGNORECASE,
)
# Разряды и десятичный разделитель: «1:24,000», «1:24 000», «2,5» и «2.5» —
# одно и то же число. Числа внутри латинских терминов (3D, MP3) не проверяем:
# их переводят словом («трёхмерные»), и цифра там не обязательна.
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"\d{1,3}(?:[ \u00a0\u202f\u2009,]\d{3})+(?:[.,]\d+)?"
    r"|\d+(?:[.,]\d+)?"
    r")(?![A-Za-z0-9])"
)

# Число, записанное словами, считается переведённым: «#1» → «первой».
NUMBER_WORDS: dict[str, tuple[str, ...]] = {
    "0": ("zero", "ноль", "нулев", "нулю", "нуле"),
    "1": ("one", "first", "single", "один", "одна", "одно", "одной", "одного", "одним", "одну", "перв"),
    "2": ("two", "second", "два", "две", "двух", "двум", "двумя", "втор"),
    "3": ("three", "third", "три", "трех", "трёх", "тремя", "трем", "трём", "трет"),
    "4": ("four", "fourth", "четыр", "четвер"),
    "5": ("five", "fifth", "пять", "пяти", "пятью", "пятый", "пятой", "пятого", "пятая", "пятое"),
    "6": ("six", "sixth", "шесть", "шести", "шестью", "шестой", "шестого", "шестеро"),
    "7": ("seven", "seventh", "семь", "семи", "семью", "седьм"),
    "8": ("eight", "eighth", "восемь", "восьми", "восьм"),
    "9": ("nine", "ninth", "девять", "девяти", "девятью", "девятый", "девятой", "девятого"),
    "10": ("ten", "tenth", "десять", "десяти", "десятью", "десятый", "десятой", "десятого"),
    "20": ("twenty", "двадцат"),
    "30": ("thirty", "тридцат"),
    "40": ("forty", "сорок"),
    "50": ("fifty", "пятьдесят", "пятдесят"),
    "60": ("sixty", "шестьдесят"),
    "70": ("seventy", "семьдесят"),
    "80": ("eighty", "восемьдесят"),
    "90": ("ninety", "девяносто"),
    "100": ("hundred", "сто", "сотн", "сотен", "сотни"),
    "1000": ("thousand", "тысяч"),
    "1000000": ("million", "миллион"),
}


@dataclass
class Finding:
    chapter: int
    block: int
    kind: str
    detail: str
    severity: str = "error"
    source: str = ""
    target: str = ""

    def location(self) -> str:
        if self.block < 0:
            return f"гл. {self.chapter + 1}"
        return f"гл. {self.chapter + 1}, абзац {self.block + 1}"

    def format(self) -> str:
        return f"{self.location()}: {self.detail}"


@dataclass
class GlossaryStat:
    original: str
    translation: str
    kind: str
    mentioned: int = 0
    matched: int = 0

    @property
    def missed(self) -> int:
        return max(self.mentioned - self.matched, 0)


@dataclass
class AuditReport:
    source: str
    output: str
    source_chapters: int = 0
    source_blocks: int = 0
    output_chapters: int = 0
    output_blocks: int = 0
    checked_blocks: int = 0
    findings: list[Finding] = field(default_factory=list)
    glossary: list[GlossaryStat] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [finding for finding in self.findings if finding.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [finding for finding in self.findings if finding.severity == "warning"]

    @property
    def glossary_mentioned(self) -> int:
        return sum(stat.mentioned for stat in self.glossary)

    @property
    def glossary_matched(self) -> int:
        return sum(stat.matched for stat in self.glossary)

    @property
    def glossary_coverage(self) -> float:
        mentioned = self.glossary_mentioned
        return self.glossary_matched / mentioned if mentioned else 1.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["errors"] = len(self.errors)
        data["warnings"] = len(self.warnings)
        data["glossary_coverage"] = round(self.glossary_coverage, 4)
        return data


def audit_books(
    source_path: str | Path,
    output_path: str | Path,
    memory: BookMemory | None = None,
    chapter_limit: int | None = None,
) -> AuditReport:
    source = EpubDocument(source_path)
    output = EpubDocument(output_path)
    report = AuditReport(
        source=str(source_path),
        output=str(output_path),
        source_chapters=len(source.chapters),
        source_blocks=sum(len(chapter.elements) for chapter in source.chapters),
        output_chapters=len(output.chapters),
        output_blocks=sum(len(chapter.elements) for chapter in output.chapters),
    )

    if report.source_chapters != report.output_chapters:
        report.findings.append(
            Finding(
                chapter=0,
                block=-1,
                kind="структура",
                detail=(
                    f"число глав не совпадает: {report.source_chapters} → "
                    f"{report.output_chapters}"
                ),
            )
        )

    pairs = list(zip(source.chapters, output.chapters))
    if chapter_limit:
        pairs = pairs[:chapter_limit]

    glossary = _GlossaryIndex(memory) if memory else None
    duplicates: dict[str, list[tuple[int, int, str]]] = defaultdict(list)

    for chapter_index, (source_chapter, output_chapter) in enumerate(pairs):
        if len(source_chapter.elements) != len(output_chapter.elements):
            report.findings.append(
                Finding(
                    chapter=chapter_index,
                    block=-1,
                    kind="структура",
                    detail=(
                        f"число блоков не совпадает: {len(source_chapter.elements)} → "
                        f"{len(output_chapter.elements)}"
                    ),
                )
            )
            continue
        source_tags = [element.name for element in source_chapter.elements]
        output_tags = [element.name for element in output_chapter.elements]
        if source_tags != output_tags:
            report.findings.append(
                Finding(
                    chapter=chapter_index,
                    block=-1,
                    kind="структура",
                    detail="последовательность блочных тегов изменилась",
                )
            )
            continue

        for block_index, (source_element, output_element) in enumerate(
            zip(source_chapter.elements, output_chapter.elements)
        ):
            report.checked_blocks += 1
            source_text = _normalized(source_element.get_text(" ", strip=True))
            target_text = _normalized(output_element.get_text(" ", strip=True))
            _check_block(
                report,
                chapter_index,
                block_index,
                source_text,
                target_text,
                source_element,
                output_element,
            )
            if glossary is not None and target_text:
                glossary.check(chapter_index, block_index, source_text, target_text, report)
            if len(target_text) >= MIN_LENGTH_FOR_DUPLICATE:
                duplicates[target_text.casefold()].append(
                    (chapter_index, block_index, source_text)
                )

    _check_duplicates(report, duplicates)
    if glossary is not None:
        report.glossary = glossary.stats()
    return report


def _check_block(
    report: AuditReport,
    chapter: int,
    block: int,
    source: str,
    target: str,
    source_element,
    output_element,
) -> None:
    def add(kind: str, detail: str, severity: str = "error") -> None:
        report.findings.append(
            Finding(
                chapter=chapter,
                block=block,
                kind=kind,
                detail=detail,
                severity=severity,
                source=_snippet(source),
                target=_snippet(target),
            )
        )

    if not target:
        add("пустой перевод", "блок пуст")
        return
    if source.casefold() == target.casefold():
        if len(source) < MIN_LENGTH_FOR_UNTRANSLATED:
            add(
                "не переведено",
                "короткий блок совпадает с исходником (имя, название или адрес)",
                "warning",
            )
        else:
            add("не переведено", "совпадает с исходником")
        return
    if MARKER_RE.search(target):
        add("маркеры", "в тексте остались служебные маркеры ⟦…⟧ / [[n]]")

    if PROMPT_LEAK_RE.search(target):
        add(
            "промпт",
            "модель вставила в перевод фрагмент служебного промпта "
            "(память книги / инструкция)",
        )

    missing = _missing_numbers(source, target)
    if missing:
        add("числа", f"пропали числа: {', '.join(sorted(missing))}")

    if len(source) >= MIN_LENGTH_FOR_RATIO:
        ratio = len(target) / max(1, len(source))
        if ratio < MIN_RATIO:
            add("длина", f"слишком короткий перевод (x{ratio:.2f})", "warning")
        elif ratio > MAX_RATIO:
            add("длина", f"слишком длинный перевод (x{ratio:.2f})", "warning")

    latin_ratio, english_words = _latin_metrics(target)
    if latin_ratio >= MIN_LATIN_RATIO and english_words >= 3:
        add(
            "латиница",
            f"похоже на английский текст (латиница {latin_ratio:.0%}, "
            f"служебных слов {english_words})",
            "warning",
        )

    source_inline = _inline_signature(source_element)
    target_inline = _inline_signature(output_element)
    if source_inline != target_inline:
        add(
            "inline-разметка",
            f"inline-теги не совпадают: {source_inline} → {target_inline}",
            "warning",
        )


def _check_duplicates(
    report: AuditReport,
    duplicates: dict[str, list[tuple[int, int, str]]],
) -> None:
    for target, entries in duplicates.items():
        source_texts = {source for _, _, source in entries}
        if len(source_texts) < 2:
            continue
        chapter, block, _ = entries[1]
        report.findings.append(
            Finding(
                chapter=chapter,
                block=block,
                kind="повтор",
                detail=f"одинаковый перевод у {len(entries)} разных абзацев",
                severity="warning",
                target=_snippet(target),
            )
        )


def _normalized(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    return " ".join(text.split())


def _snippet(text: str, limit: int = 120) -> str:
    text = _normalized(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _number_tokens(text: str) -> list[str]:
    tokens = []
    for match in NUMBER_RE.finditer(text):
        # «carbon-14 датирование» → «радиоуглеродное датирование»: в составных
        # терминах цифра не обязательна, смысл передаётся словом.
        start, end = match.span()
        if start >= 2 and text[start - 1] == "-" and text[start - 2].isascii():
            if text[start - 2].isalpha():
                continue
        # «9/11» → «11 сентября»: пары через дробь записывают даты и дроби,
        # и порядок частей при переводе меняется.
        if start >= 2 and text[start - 1] == "/" and text[start - 2].isdigit():
            continue
        if end + 1 < len(text) and text[end] == "/" and text[end + 1].isdigit():
            continue
        digits = re.sub(r"\D", "", match.group())
        if digits:
            tokens.append(digits.lstrip("0") or "0")
    return tokens


def _number_in_words(number: str, text: str) -> bool:
    forms = NUMBER_WORDS.get(number)
    if not forms:
        return False
    words = [word.casefold().replace("ё", "е") for word in WORD_RE.findall(text)]
    for form in forms:
        form = form.replace("ё", "е")
        for word in words:
            if word == form or (len(form) >= 4 and word.startswith(form)):
                return True
    return False


def _missing_numbers(source: str, target: str) -> list[str]:
    source_numbers = Counter(_number_tokens(source))
    target_numbers = Counter(_number_tokens(target))
    missing: list[str] = []
    for number, count in source_numbers.items():
        deficit = count - target_numbers.get(number, 0)
        if deficit <= 0 or _number_in_words(number, target):
            continue
        missing.extend([number] * deficit)
    return missing


def _latin_metrics(text: str) -> tuple[float, int]:
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return 0.0, 0
    latin = sum(1 for character in letters if character.isascii())
    words = [word.casefold() for word in re.findall(r"[A-Za-z]+", text)]
    english = sum(1 for word in words if word in ENGLISH_WORDS)
    return latin / len(letters), english


def _inline_signature(element) -> tuple[tuple[str, str], ...]:
    tags = element.find_all(["em", "strong", "a", "i", "b"])
    return tuple((tag.name, str(tag.get("href") or "")) for tag in tags)


def _roots(translation: str) -> list[str]:
    words = WORD_RE.findall(translation)
    roots = []
    for word in words:
        word = word.casefold().replace("ё", "е")
        roots.append(word[:GLOSSARY_ROOT] if len(word) >= GLOSSARY_ROOT else word)
    return roots


def _translation_present(translation: str, target: str) -> bool:
    normalized = target.casefold().replace("ё", "е")
    return any(root in normalized for root in _roots(translation))


class _GlossaryIndex:
    def __init__(self, memory: BookMemory) -> None:
        self.entries: dict[str, tuple[str, str, str]] = {}
        for character in memory.characters:
            if character.translation:
                self.entries.setdefault(
                    character.name.casefold(),
                    (character.name, character.translation, "character"),
                )
        for term in memory.terms:
            if term.translation:
                self.entries.setdefault(
                    term.original.casefold(),
                    (term.original, term.translation, term.kind or "term"),
                )
        self.single = {
            key: value for key, value in self.entries.items() if " " not in key
        }
        self.phrases = []
        for key, value in self.entries.items():
            if " " in key:
                pattern = re.compile(rf"(?<!\w){re.escape(value[0])}(?!\w)", re.IGNORECASE)
                self.phrases.append((pattern, value))
        self.stats_by_key: dict[str, GlossaryStat] = {
            key: GlossaryStat(original=value[0], translation=value[1], kind=value[2])
            for key, value in self.entries.items()
        }
        self.missed_entities: set[str] = set()

    def check(
        self,
        chapter: int,
        block: int,
        source: str,
        target: str,
        report: AuditReport,
    ) -> None:
        words: set[str] = set()
        for word in WORD_RE.findall(source):
            key = word.casefold()
            words.add(key)
            for suffix in ("’s", "'s"):
                if key.endswith(suffix):
                    words.add(key[: -len(suffix)])
                    break
        mentioned = [
            value for key, value in self.single.items() if key in words
        ]
        mentioned.extend(
            value for pattern, value in self.phrases if pattern.search(source)
        )
        for original, translation, _ in mentioned:
            key = original.casefold()
            stat = self.stats_by_key[key]
            stat.mentioned += 1
            if _translation_present(translation, target):
                stat.matched += 1
            elif key not in self.missed_entities:
                self.missed_entities.add(key)
                report.findings.append(
                    Finding(
                        chapter=chapter,
                        block=block,
                        kind="глоссарий",
                        detail=f"{original} → ожидалось «{translation}», в переводе нет",
                        severity="warning",
                        source=_snippet(source),
                        target=_snippet(target),
                    )
                )

    def stats(self) -> list[GlossaryStat]:
        values = [stat for stat in self.stats_by_key.values() if stat.mentioned]
        values.sort(key=lambda stat: (-stat.missed, -stat.mentioned, stat.original.casefold()))
        return values


def format_report(report: AuditReport, max_examples: int = 15) -> str:
    lines = [
        f"Источник: {report.source}",
        f"Перевод:  {report.output}",
        f"Глав: {report.source_chapters} → {report.output_chapters}, "
        f"блоков: {report.source_blocks} → {report.output_blocks}",
        f"Проверено блоков: {report.checked_blocks}",
        f"Ошибки: {len(report.errors)}, предупреждения: {len(report.warnings)}",
    ]
    if report.glossary_mentioned:
        lines.append(
            f"Глоссарий: упоминаний {report.glossary_mentioned}, "
            f"покрытие {report.glossary_coverage:.1%}"
        )
    for finding in report.findings[:max_examples]:
        marker = "!" if finding.severity == "error" else "~"
        lines.append(f"  {marker} {finding.format()}")
        if finding.source:
            lines.append(f"      EN: {finding.source}")
        if finding.target:
            lines.append(f"      RU: {finding.target}")
    if len(report.findings) > max_examples:
        lines.append(f"  … ещё {len(report.findings) - max_examples}")
    if report.glossary:
        missed = [stat for stat in report.glossary if stat.missed][:10]
        if missed:
            lines.append("Глоссарий, худшие совпадения:")
            for stat in missed:
                lines.append(
                    f"  {stat.original} → «{stat.translation}»: "
                    f"{stat.matched}/{stat.mentioned}"
                )
    return "\n".join(lines)
