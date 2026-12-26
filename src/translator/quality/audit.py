from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..documents.inline import leftover_markers, literal_markers, visible
from ..documents.loader import element_name, element_text, inline_signature, load_document
from ..memory.book import BookMemory
from ..verbatim import (
    REASON_ABBREVIATION,
    is_ambiguous_word,
    is_verbatim,
    verbatim_reason,
)
from .runlog import file_sha256

MIN_RATIO = 0.4
MAX_RATIO = 3.0
MIN_LENGTH_FOR_RATIO = 40
MIN_LENGTH_FOR_UNTRANSLATED = 60
MIN_LATIN_RATIO = 0.4
MIN_LETTERS_FOR_LATIN = 20
# Ниже этой длины метрика «латиница» блок не видит: ей нужны и доля, и три
# служебных слова, а «Go quickly.» остаётся незамеченным. Для короткого блока
# вопрос решается прямо — есть ли в нём буквы целевого языка.
SHORT_BLOCK_CHARS = 20
MIN_LENGTH_FOR_DUPLICATE = 80
GLOSSARY_ROOT = 4
# Аудит смотрит книгу с кириллическим целевым языком — на том же предположении
# стоит метрика «латиница». Оба правила совпадают с проверкой валидатора
# (`CYRILLIC_RE`, `LATIN_RE` в pipeline/validate.py): валидатор действует на
# каждой выдаче, аудит — на уже собранной книге, и разойтись они не должны.
CYRILLIC_RE = re.compile(r"[а-яёіїєґ]", re.IGNORECASE)
LATIN_RE = re.compile(r"[a-z]", re.IGNORECASE)

ENGLISH_WORDS = {
    "the", "and", "of", "to", "was", "were", "that", "this", "he", "she",
    "it", "they", "in", "on", "at", "had", "has", "have", "with", "for",
    "his", "her", "their", "you", "not", "but", "from", "said", "would",
}

WORD_RE = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*", re.UNICODE)
PROMPT_LEAK_RE = re.compile(
    r"памят[ьи]\s+(?:о\s+книге|книги|переводов)"
    r"|book\s+memory"
    r"|must\s+be\s+followed"
    # Модель иногда переводит сам служебный заголовок: «ПАМЯТЬ О КНИГЕ
    # (следует соблюдать точно)».
    r"|следует\s+соблюдать\s+точно"
    r"|соблюдать\s+(?:точно|строго)",
    re.IGNORECASE,
)
# Разряды и десятичный разделитель: «1:24,000», «1:24 000», «2,5» и «2.5» —
# одно и то же число. Числа внутри латинских терминов (3D, MP3) не проверяем:
# их переводят словом («трёхмерные»), и цифра там не обязательна. Атомарная
# группа не даёт откатиться с «48.6M» до «48», когда за дробью стоит суффикс.
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<number>(?>"
    r"[1-9]\d{0,2}(?:[ \u00a0\u202f\u2009,]\d{3})+(?:[.,]\d+)?"
    r"|\d+(?:[.,]\d+)?"
    r"))(?:[KMB](?![A-Za-z]))?(?![A-Za-z0-9])"
)
# Время: «5:39 P.M.» и «17:39» — один момент, а не числа 5 и 39. Точка вместо
# двоеточия («9.30 p.m.») допускается только с признаками времени, иначе под
# правило попала бы любая десятичная дробь.
TIME_RE = re.compile(
    r"(?<!\d)(?P<hour>\d{1,2})"
    r"(?::(?P<minute>\d{2})"
    r"|\.(?P<dot_minute>\d{2})(?=\s*(?:[ap]\.?\s*m\.?|вечера|вечора|дня|утра|ранку|ночи|ночі)))"
    r"(?:\s*(?P<meridiem>[ap]\.?\s*m\.?|вечера|вечора|дня|утра|ранку|ночи|ночі))?"
    r"(?!\d)",
    re.IGNORECASE,
)

# Число, записанное словами, считается переведённым: «#1» → «первой».
NUMBER_WORDS: dict[str, tuple[str, ...]] = {
    "0": ("zero", "ноль", "нулев", "нулю", "нуле", "нуль"),
    "1": ("one", "first", "single", "один", "одна", "одно", "одной", "одного", "одним", "одну", "перв", "перш", "одніє", "одній"),
    "2": ("two", "second", "два", "две", "двух", "двум", "двумя", "втор", "двох", "двом", "двома", "друг"),
    "3": ("three", "third", "три", "трех", "трёх", "тремя", "трем", "трём", "трет", "трьох", "трьом"),
    "4": ("four", "fourth", "четыр", "четвер", "чотир"),
    "5": ("five", "fifth", "пять", "пяти", "пятью", "пятый", "пятой", "пятого", "пятая", "пятое", "п'ят", "п’ят"),
    "6": ("six", "sixth", "шесть", "шести", "шестью", "шестой", "шестого", "шестеро", "шіст", "шост"),
    "7": ("seven", "seventh", "семь", "семи", "семью", "седьм", "сім", "сьом"),
    "8": ("eight", "eighth", "восемь", "восьми", "восьм", "вісім"),
    "9": ("nine", "ninth", "девять", "девяти", "девятью", "девятый", "девятой", "девятого", "дев'ят", "дев’ят"),
    "10": ("ten", "tenth", "десять", "десяти", "десятью", "десятый", "десятой", "десятого", "десят"),
    "11": ("eleven", "eleventh", "одиннадцать", "одиннадцат"),
    "12": ("twelve", "twelfth", "двенадцать", "двенадцат"),
    "13": ("thirteen", "thirteenth", "тринадцать", "тринадцат"),
    "14": ("fourteen", "fourteenth", "четырнадцать", "четырнадцат"),
    "15": ("fifteen", "fifteenth", "пятнадцать", "пятнадцат"),
    "16": ("sixteen", "sixteenth", "шестнадцать", "шестнадцат"),
    "17": ("seventeen", "seventeenth", "семнадцать", "семнадцат"),
    "18": ("eighteen", "eighteenth", "восемнадцать", "восемнадцат"),
    "19": ("nineteen", "nineteenth", "девятнадцать", "девятнадцат"),
    "20": ("twenty", "двадцат", "двадцят"),
    "24": (
        "twenty-four",
        "двадцать четыре",
        "двадцать четырёх",
        "двадцати четырёх",
        "двадцатью четырьмя",
        "двадцатичетырех",
        "круглосуточн",
        "суточн",
    ),
    "30": ("thirty", "тридцат", "тридцят"),
    "40": ("forty", "сорок"),
    "50": ("fifty", "пятьдесят", "пятдесят", "п'ятдесят", "п’ятдесят"),
    "60": ("sixty", "шестьдесят", "шістдесят"),
    "70": ("seventy", "семьдесят", "сімдесят"),
    "80": ("eighty", "восемьдесят", "вісімдесят"),
    "90": ("ninety", "девяносто", "дев'яност", "дев’яност"),
    "100": ("hundred", "сто", "сотн", "сотен", "сотни"),
    "1000": ("thousand", "тысяч", "тисяч"),
    "1000000": ("million", "миллион", "мільйон"),
}


@dataclass
class Finding:
    """Замечание аудита. `source` — фрагмент исходника блока: по нему правка
    проверяет, что указанный адрес всё ещё про тот же текст."""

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
    source_sha256: str = ""
    output_sha256: str = ""
    source_chapters: int = 0
    source_blocks: int = 0
    output_chapters: int = 0
    output_blocks: int = 0
    checked_blocks: int = 0
    findings: list[Finding] = field(default_factory=list)
    glossary: list[GlossaryStat] = field(default_factory=list)
    # Итог смысловой проверки (`SemanticResult.as_dict()`): None — судья не запускался.
    # Без него отчёт, где судья упал на каждой паре, неотличим от чисто проверенного.
    semantic: dict | None = None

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


def block_pairs(
    source_path: str | Path,
    output_path: str | Path,
    chapter_limit: int | None = None,
) -> list[tuple[int, int, str, str]]:
    """Пары «исходник / перевод» по блочным элементам: глава, блок, тексты.

    Глава с расхождением структуры пропускается целиком — в ней блоки не
    гарантированно соответствуют друг другу. Формальный аудит сообщает о таком
    расхождении замечанием «структура», поэтому здесь оно только молча
    отбрасывается.
    """
    source = load_document(source_path)
    output = load_document(output_path)
    chapters = list(zip(source.chapters, output.chapters))
    if chapter_limit:
        chapters = chapters[:chapter_limit]

    pairs: list[tuple[int, int, str, str]] = []
    for chapter_index, (source_chapter, output_chapter) in enumerate(chapters):
        if len(source_chapter.elements) != len(output_chapter.elements):
            continue
        if [element_name(element) for element in source_chapter.elements] != [
            element_name(element) for element in output_chapter.elements
        ]:
            continue
        for block_index, (source_element, output_element) in enumerate(
            zip(source_chapter.elements, output_chapter.elements)
        ):
            pairs.append(
                (
                    chapter_index,
                    block_index,
                    normalized_text(element_text(source_element)),
                    normalized_text(element_text(output_element)),
                )
            )
    return pairs


def audit_books(
    source_path: str | Path,
    output_path: str | Path,
    memory: BookMemory | None = None,
    chapter_limit: int | None = None,
    keep: Iterable[str] = (),
) -> AuditReport:
    """Замечания к готовой книге.

    `keep` — имена из глоссария того же прогона: дословный класс блока решается
    по нему, и без него аудит расходится с переводом (см. `keep_names`).
    """
    source = load_document(source_path)
    output = load_document(output_path)
    report = AuditReport(
        source=str(source_path),
        output=str(output_path),
        # Контрольные суммы связывают отчёт с этими байтами книг: `fix` по отчёту,
        # снятому с другой версии, выбирал бы блоки по прежним позициям.
        source_sha256=file_sha256(source_path),
        output_sha256=file_sha256(output_path),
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
        uncovered = list(getattr(source_chapter, "uncovered", ()))
        if uncovered:
            lost = sum(chars for _, chars in uncovered)
            report.findings.append(
                Finding(
                    chapter=chapter_index,
                    block=-1,
                    kind="структура",
                    detail=(
                        f"текст вне переведённых блоков остался исходником — {lost} зн.: "
                        + ", ".join(f"{tag} — {chars} зн." for tag, chars in uncovered)
                    ),
                    severity="warning",
                )
            )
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
        source_tags = [element_name(element) for element in source_chapter.elements]
        output_tags = [element_name(element) for element in output_chapter.elements]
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
            source_text = normalized_text(element_text(source_element))
            target_text = normalized_text(element_text(output_element))
            _check_block(
                report,
                chapter_index,
                block_index,
                source_text,
                target_text,
                source_element,
                output_element,
                keep,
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


def _lost_content(source: tuple, target: tuple) -> bool:
    """Пропал узел, который текстом не выразить: картинка, ссылка с адресом,
    вложенный объект DOCX. Это ошибка, а не косметика: правка собирает inline-узлы
    по шаблону исходника и способна вернуть объект на место."""

    def content(items: tuple) -> list:
        kept = []
        for item in items:
            if not isinstance(item, tuple):
                continue
            name = item[0]
            href = item[1] if len(item) > 1 else ""
            if name in ("img", "link", "object") or (name == "a" and href):
                kept.append(item)
        return kept

    remaining = content(target)
    for item in content(source):
        if item in remaining:
            remaining.remove(item)
        else:
            return True
    return False


def _check_block(
    report: AuditReport,
    chapter: int,
    block: int,
    source: str,
    target: str,
    source_element,
    output_element,
    keep: Iterable[str] = (),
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

    if not visible(target, literal_markers(source, ())):
        # «Перевод» из одних маркеров (`⟦1⟧⟦/1⟧` вместо `<em>…</em>`) — пустой блок:
        # как строка он непустой, и без этой правки узел исчезал из главы молча.
        # Скобки, написанные в самом исходнике, блок держат: они его текст.
        if not source:
            return  # пустая вёрстка (отбивка, `<p></p>`): переводить было нечего
        add("пустой перевод", "блок пуст")
        return
    if (
        not WORD_RE.search(target)
        and WORD_RE.search(source)
        and not is_verbatim(source, keep)
    ):
        # Из блока пропали все буквы: «“ YOUUUU BIIIIITCH !”» → ««»». Как строка он
        # непустой, точки не считаются текстом, и без этого замечания перевод
        # терялся молча.
        add("пустой перевод", "в блоке не осталось букв")
        return
    if source.casefold() == target.casefold():
        reason = verbatim_reason(source, keep)
        if reason is not None:
            if reason == REASON_ABBREVIATION and is_ambiguous_word(source):
                # «PM» и «NO» выглядят как сокращение и читаются как английское
                # слово. Правило не решает, что из них в этом блоке, поэтому
                # замечание остаётся — только предупреждением, а не ошибкой:
                # `fix` не гоняет его к модели, а человек видит причину.
                add(
                    "не переведено",
                    f"блок оставлен дословно как {reason}, но это и английское слово",
                    "warning",
                )
            return
        if len(source) < MIN_LENGTH_FOR_UNTRANSLATED:
            add(
                "не переведено",
                "короткий блок совпадает с исходником (имя, название или адрес)",
                "warning",
            )
        else:
            add("не переведено", "совпадает с исходником")
        return
    if leftover_markers(source, target):
        add("маркеры", "в тексте остались служебные маркеры ⟦…⟧ / [[n]]")
    if (
        len(target) < SHORT_BLOCK_CHARS
        and LATIN_RE.search(target)
        and not CYRILLIC_RE.search(target)
    ):
        # Короткий блок целиком латиницей метрика «латиница» не ловит: ей нужны
        # ≥20 букв и три служебных слова, а «Go quickly.» — десять. Валидатор
        # такой ответ отвергает, и аудит обязан видеть то же: иначе непереведённый
        # блок уходит в книгу без единого замечания. Текст третьего письма (арабская
        # вывеска) не трогаем — в нём латиницы нет.
        if not is_verbatim(source, keep):
            add("латиница", "короткий блок оставлен латиницей — не переведён")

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

    source_inline = inline_signature(source_element)
    target_inline = inline_signature(output_element)
    if source_inline != target_inline:
        add(
            "inline-разметка",
            f"inline-теги не совпадают: {source_inline} → {target_inline}",
            "error" if _lost_content(source_inline, target_inline) else "warning",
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
                source=_snippet(entries[1][2]),
                target=_snippet(target),
            )
        )


def normalized_text(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    return " ".join(text.split())


def _snippet(text: str, limit: int = 120) -> str:
    text = normalized_text(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _number_tokens(text: str) -> list[str]:
    times = list(TIME_RE.finditer(text))
    spans = [match.span() for match in times]
    tokens = [_time_token(match) for match in times]
    for match in NUMBER_RE.finditer(text):
        # «carbon-14 датирование» → «радиоуглеродное датирование»: в составных
        # терминах цифра не обязательна, смысл передаётся словом.
        start, end = match.span()
        if any(start >= span_start and end <= span_end for span_start, span_end in spans):
            continue
        if start >= 2 and text[start - 1] == "-" and text[start - 2].isascii():
            if text[start - 2].isalpha():
                continue
        # «9/11» → «11 сентября»: пары через дробь записывают даты и дроби,
        # и порядок частей при переводе меняется.
        if start >= 2 and text[start - 1] == "/" and text[start - 2].isdigit():
            continue
        if end + 1 < len(text) and text[end] == "/" and text[end + 1].isdigit():
            continue
        # «.50-cal» → «крупнокалиберный пулемёт», «7.62-mm» → «семимиллиметровка»:
        # цифра внутри составного термина переходит в слово.
        if (
            end + 1 < len(text)
            and text[end] == "-"
            and text[end + 1].isascii()
            and text[end + 1].isalpha()
        ):
            continue
        tokens.append(_canonical_number(match.group("number")))
    return tokens


def _canonical_number(raw: str) -> str:
    text = re.sub(r"\s+", "", raw)
    if "," in text:
        # «1,234,000» — разряды, «48,6» — десятичная запятая.
        if re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+(?:[.,]\d+)?", text):
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
    integer, dot, fraction = text.partition(".")
    integer = integer.lstrip("0") or "0"
    if dot:
        fraction = fraction.rstrip("0")
        return f"{integer}.{fraction}" if fraction else integer
    return integer


def _time_token(match: re.Match) -> str:
    hour = int(match.group("hour"))
    minute = int(match.group("minute") or match.group("dot_minute"))
    meridiem = re.sub(r"[^a-zа-я]", "", (match.group("meridiem") or "").casefold())
    if meridiem.startswith("p") or meridiem in {"вечера", "вечора", "дня"}:
        if hour < 12:
            hour += 12
    elif meridiem.startswith("a") or meridiem in {"утра", "ранку", "ночи", "ночі"}:
        if hour == 12:
            hour = 0
    return f"@{hour:02d}:{minute:02d}"


def _fold_word(word: str) -> str:
    return word.casefold().replace("ё", "е").replace("’", "'")


def _number_in_words(number: str, text: str) -> bool:
    forms = NUMBER_WORDS.get(number)
    if not forms:
        return False
    words = [_fold_word(word) for word in WORD_RE.findall(text)]
    folded_text = " ".join(_fold_word(text).split())
    for form in forms:
        form = _fold_word(form)
        if " " in form:
            # «двадцать четыре» — несколько слов подряд, ищем во всём тексте.
            if re.search(rf"(?<!\w){re.escape(form)}(?!\w)", folded_text):
                return True
            continue
        for word in words:
            if word == form or (len(form) >= 4 and word.startswith(form)):
                return True
    return False


def _time_without_minutes(token: str, target: str, target_numbers: Counter) -> bool:
    hour_text, minute = token[1:].split(":")
    if minute != "00":
        return False
    hour = int(hour_text)
    candidates = {hour}
    if hour >= 13:
        candidates.add(hour - 12)
    elif hour >= 1:
        candidates.add(hour + 12)
    return any(
        target_numbers.get(str(candidate))
        or _number_in_words(str(candidate), target)
        for candidate in candidates
    )


def _elided_century_year(number: str, source: str, target_numbers: Counter) -> bool:
    """«in ’68» → «в 1968 году»: сокращённый апострофом год остаётся тем же годом.

    Сокращение узнаётся по апострофу перед двумя цифрами: «the 68th regiment» →
    «1968» таким не считается и остаётся ошибкой.
    """
    if len(number) != 2 or not number.isdigit():
        return False
    if not re.search(rf"[’']{number}(?![0-9])", source):
        return False
    return any(
        len(token) == 4
        and token.endswith(number)
        and token[:2] in {"18", "19", "20"}
        for token in target_numbers
    )


def _missing_numbers(source: str, target: str) -> list[str]:
    source_numbers = Counter(_number_tokens(source))
    target_numbers = Counter(_number_tokens(target))
    missing: list[str] = []
    for number, count in source_numbers.items():
        deficit = count - target_numbers.get(number, 0)
        if deficit <= 0:
            continue
        if number.startswith("@"):
            if _time_without_minutes(number, target, target_numbers):
                continue
        elif _number_in_words(number, target):
            continue
        elif _elided_century_year(number, source, target_numbers):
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
    if report.semantic:
        semantic = report.semantic
        lines.append(
            f"Смысл: пар {semantic['pairs']}, без ответа {semantic['unknown']}, "
            f"ошибок запроса {semantic['errors']}, покрытие {semantic['coverage']:.1%}"
            + ("" if semantic["complete"] else " — проверка неполная")
        )
    for finding in report.findings[:max_examples]:
        marker = "!" if finding.severity == "error" else "~"
        lines.append(f"  {marker} {finding.format()}")
        # Метки языков не пишутся: аудит судит любую пару, а «EN»/«RU» на
        # украинском переводе называют строки не тем, чем они являются.
        if finding.source:
            lines.append(f"      исходник: {finding.source}")
        if finding.target:
            lines.append(f"      перевод: {finding.target}")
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
