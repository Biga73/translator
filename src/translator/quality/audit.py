from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from ..documents.inline import leftover_markers, literal_markers, visible
from ..documents.loader import element_name, element_text, inline_signature, load_document
from ..memory.book import BookMemory, Character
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
    # (следует соблюдать точно)». Голое «соблюдать строго» — обычная проза
    # («приказ соблюдать строго»): утечкой считается фраза в скобках, а не
    # глагол в обычном предложении.
    r"|следует\s+соблюдать\s+точно"
    r"|соблюдать\s+(?:точно|строго)\s*\)",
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
_MERIDIEM = r"[ap]\.?\s*m\.?"
_DAYPART = r"вечера|вечора|дня|утра|ранку|ночи|ночі"
# «Часы» обязаны быть часами: «44:59» — минуты и секунды таймера, а не время
# суток, и засчитывать их отметкой значило бы прятать пропавшие числа.
_HOURS = r"(?:[01]?\d|2[0-3])"
_HOURS12 = r"(?:1[0-2]|[1-9])"
_SPACES = r"[ \u00a0\u202f]*"
TIME_RE = re.compile(
    r"(?<!\d)(?P<hour>" + _HOURS + r")"
    # Пробел после двоеточия — опечатка вёрстки («21: 44:59»), а не граница
    # времени: без него стенограмма не сходилась сама с собой в переводе.
    # Секунды в отметку не входят — они и так остаются числом с обеих сторон.
    r"(?::" + _SPACES + r"(?P<minute>\d{2})"
    r"|\.(?P<dot_minute>\d{2})(?=\s*(?:" + _MERIDIEM + r"|" + _DAYPART + r")))"
    r"(?:\s*(?P<meridiem>" + _MERIDIEM + r"|" + _DAYPART + r"))?"
    r"(?!\d)"
    # Час без минут («2 P.M.») — тот же момент, что «14:00»: без этой ветки
    # проверка чисел сравнивала бы 2 с 14, а правило «не осталось букв» —
    # видело бы потерянный текст там, где значок времени перешёл в 24-часовой
    # формат. Голый час берётся только с латинским meridiem: русское «4 дня»
    # чаще срок, а не час, и превращать его в отметку времени нельзя.
    r"|(?<!\d)(?P<bare_hour>" + _HOURS12 + r")" + _SPACES + r"(?P<bare_meridiem>"
    + _MERIDIEM
    + r")(?![\w\d])",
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


# Отдельный тип замечания, а не «глоссарий»: блок переведён, там стоит другое
# написание той же личности. Правка за таким блоком спросит модель заново и
# получит тот же вариант — шум вместо работы.
VARIANT_KIND = "названо иначе"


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
    # Тот же человек назван другим вариантом памяти: замечание остаётся, но это
    # не пропуск — переписывание блока его не чинит, чинить надо память.
    renamed: int = 0

    @property
    def missed(self) -> int:
        return max(self.mentioned - self.matched - self.renamed, 0)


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
    def glossary_renamed(self) -> int:
        return sum(stat.renamed for stat in self.glossary)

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
    terms: dict[str, str] | None = None,
) -> AuditReport:
    """Замечания к готовой книге.

    `keep` — имена из глоссария того же прогона: дословный класс блока решается
    по нему, и без него аудит расходится с переводом (см. `keep_names`).
    `terms` — термины того же глоссария: перевод принял и их тоже, и проверять
    его надо той же мерой, что и именами памяти.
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

    # Имена из `keep` глоссария перевод вправе оставить дословно — по ним
    # блоки не обвиняются. Термины же проверяются, но по своим переводам,
    # поэтому пересекающиеся с keep исходники исключены заранее.
    keep_keys = {name.casefold() for name in keep}
    glossary_terms = {
        original: translation
        for original, translation in (terms or {}).items()
        if original.casefold() not in keep_keys
    }
    glossary = _GlossaryIndex(memory, glossary_terms) if (memory or glossary_terms) else None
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

    # Структура проверяется раньше текстовых исходов: дословный эхо-ответ,
    # пустой перевод и «не осталось букв» раньше выходили по return мимо
    # сверки inline, и потерянная картинка или ссылка в таком блоке не
    # замечалась ни одним правилом.
    source_inline = inline_signature(source_element)
    target_inline = inline_signature(output_element)
    if source_inline != target_inline:
        add(
            "inline-разметка",
            f"inline-теги не совпадают: {source_inline} → {target_inline}",
            "error" if _lost_content(source_inline, target_inline) else "warning",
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
        and not _clock_time_only(source)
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
    markers_leaked = leftover_markers(source, target)
    if markers_leaked:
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
    if not markers_leaked:
        extra = _extra_numbers(source, target)
        if extra:
            add("числа", f"лишние числа: {', '.join(sorted(extra))}", "warning")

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


def _check_duplicates(
    report: AuditReport,
    duplicates: dict[str, list[tuple[int, int, str]]],
) -> None:
    for target, entries in duplicates.items():
        source_texts = {source for _, _, source in entries}
        if len(source_texts) < 2:
            continue
        # Все повторные места, кроме первого: правка чинит адрес по исходнику,
        # и один указатель на группу оставил бы остальные повторы в книге.
        for chapter, block, source in entries[1:]:
            report.findings.append(
                Finding(
                    chapter=chapter,
                    block=block,
                    kind="повтор",
                    detail=f"одинаковый перевод у {len(entries)} разных абзацев",
                    severity="warning",
                    source=_snippet(source),
                    target=_snippet(target),
                )
            )


def normalized_text(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    return " ".join(text.split())


def _snippet(text: str, limit: int = 120) -> str:
    text = normalized_text(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _number_entries(text: str) -> list[tuple[str, int]]:
    """Числовые токены с концом вхождения: `(token, смещение после)`.

    Смещение нужно проверкам, которые отличают «5» в «7-й» от той же цифры в
    «5 декабря»: сама форма приписана токену, а не числу.
    """
    entries: list[tuple[str, int]] = []
    times = list(TIME_RE.finditer(text))
    spans = [match.span() for match in times]
    for match in times:
        entries.append((_time_token(match), match.end()))
    for match in NUMBER_RE.finditer(text):
        # «carbon-14 датирование» → «радиоуглеродное датирование»: в составных
        # терминах цифра не обязательна, смысл передаётся словом.
        start, end = match.span()
        raw = match.group("number")
        # Разрядная группа («39,853/1347HRS») — не половина даты через дробь:
        # соседний слеш режет военное время, а не число.
        grouped = "," in raw or " " in raw
        if any(start >= span_start and end <= span_end for span_start, span_end in spans):
            continue
        # Кириллица здесь наравне с латиницей: «Стегано-1» и «Steganos-1» —
        # одна и та же примета составного термина.
        if start >= 2 and text[start - 1] == "-" and text[start - 2].isalpha():
            continue
        # «9/11» → «11 сентября»: пары через дробь записывают даты и дроби,
        # и порядок частей при переводе меняется.
        if not grouped and start >= 2 and text[start - 1] == "/" and text[start - 2].isdigit():
            continue
        if not grouped and end + 1 < len(text) and text[end] == "/" and text[end + 1].isdigit():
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
        entries.append((_canonical_number(raw), match.end()))
    return entries


def _number_tokens(text: str) -> list[str]:
    return [token for token, _ in _number_entries(text)]


def _clock_time_only(text: str) -> bool:
    """Блок — одна часовая метка: «2 P.M.», «9.30 p.m.», «14:45».

    Такой блок переводится в 24-часовую запись, и букв в переводе не остаётся:
    «2 P.M.» → «14:00». Правило «не осталось букв» иначе ловило бы законный
    перевод как потерянный текст.
    """
    tokens = _number_tokens(text)
    return bool(tokens) and all(token.startswith("@") for token in tokens) and not WORD_RE.search(
        TIME_RE.sub("", text)
    )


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
    hour = int(match.group("hour") or match.group("bare_hour"))
    minute = int(match.group("minute") or match.group("dot_minute") or "0")
    meridiem = re.sub(
        r"[^a-zа-я]",
        "",
        (match.group("meridiem") or match.group("bare_meridiem") or "").casefold(),
    )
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


# Число из слов: «thirty-four» → 34, «two hundred» → 200, «ноль запятая девять»
# → 0.9. Только точные именительные формы — словоизменение («пяти», «сорока»)
# сюда не входит, его держат NUMBER_WORDS.
_WORD_UNITS = {
    "zero": 0, "ноль": 0, "нуль": 0,
    "one": 1, "один": 1, "одна": 1, "одно": 1,
    "two": 2, "два": 2, "две": 2,
    "three": 3, "три": 3,
    "four": 4, "четыре": 4, "чотири": 4,
    "five": 5, "пять": 5,
    "six": 6, "шесть": 6,
    "seven": 7, "семь": 7,
    "eight": 8, "восемь": 8,
    "nine": 9, "девять": 9,
}
_WORD_TEENS = {
    "ten": 10, "десять": 10,
    "eleven": 11, "одиннадцать": 11, "одинадцять": 11,
    "twelve": 12, "двенадцать": 12, "дванадцять": 12,
    "thirteen": 13, "тринадцать": 13, "тринадцять": 13,
    "fourteen": 14, "четырнадцать": 14, "чотирнадцять": 14,
    "fifteen": 15, "пятнадцать": 15,
    "sixteen": 16, "шестнадцать": 16,
    "seventeen": 17, "семнадцать": 17,
    "eighteen": 18, "восемнадцать": 18,
    "nineteen": 19, "девятнадцать": 19,
}
_WORD_TENS = {
    "twenty": 20, "двадцать": 20, "двадцять": 20,
    "thirty": 30, "тридцать": 30, "тридцять": 30,
    "forty": 40, "сорок": 40,
    "fifty": 50, "пятьдесят": 50, "п'ятдесят": 50,
    "sixty": 60, "шестьдесят": 60, "шістдесят": 60,
    "seventy": 70, "семьдесят": 70, "сімдесят": 70,
    "eighty": 80, "восемьдесят": 80, "вісімдесят": 80,
    "ninety": 90, "девяносто": 90,
}
_WORD_HUNDREDS = {
    "сто": 100, "двести": 200, "двісті": 200, "триста": 300,
    "четыреста": 400, "чотириста": 400, "пятьсот": 500, "п'ятсот": 500,
    "шестьсот": 600, "шістсот": 600, "семьсот": 700, "сімсот": 700,
    "восемьсот": 800, "вісімсот": 800, "девятьсот": 900, "дев'ятсот": 900,
}
_WORD_THOUSANDS = {"thousand": 1000, "тысяч": 1000, "тисяч": 1000}
_WORD_POINT = {"point", "comma", "запятая", "целых", "целая", "цілих"}
# «oh» — произнесённый ноль: «oh-three-twenty-nine» = 3:29.
_WORD_CONNECTORS = {"and", "oh", "и", "і", "та"}
_WORD_NUMBER_INDEX: dict[str, int] = {}
for _mapping in (_WORD_UNITS, _WORD_TEENS, _WORD_TENS, _WORD_HUNDREDS, _WORD_THOUSANDS):
    for _word, _value in _mapping.items():
        _WORD_NUMBER_INDEX.setdefault(_word, _value)
_WORD_NUMBER_INDEX["hundred"] = 100


def _compose_number_run(run: list[int | None]) -> set[str]:
    strings: set[str] = set()
    if any(value is None for value in run):
        index = run.index(None)
        head = [value for value in run[:index] if value is not None]
        tail = [value for value in run[index + 1 :] if value is not None]
        if head and tail:
            strings.add("".join(str(value) for value in head) + "." + "".join(str(value) for value in tail))
        return strings
    for value in run:
        strings.add(str(value))
    pairs: list[str] = []
    index = 0
    while index < len(run):
        value = run[index]
        if 10 <= value < 100 and index + 1 < len(run) and run[index + 1] < 10:
            pairs.append(str(value + run[index + 1]))
            index += 2
        else:
            index += 1
    for pair in pairs:
        strings.add(pair)
    if pairs:
        strings.add("".join(pairs))
    if run and all(value < 10 for value in run):
        # «three-eight-six» → 386, «Nine-one-one» → 911
        strings.add("".join(str(value) for value in run))
    else:
        total = 0
        for value in run:
            if value in (100, 1000):
                total = (total or 1) * value
            else:
                total += value
        if total:
            strings.add(str(total))
    return strings


def _word_number_strings(text: str) -> set[str]:
    """Числа, которые текст уже выражает словами: «тридцать пять» — это 35.

    Составные слова («thirty-four») и цепочки («two hundred and eighty»,
    «ноль запятая девять») разбираются по частям; из цепочки берутся и части
    («двадцать» в «двадцать два» — 20), и целое.
    """
    run: list[int | None] = []
    covered: set[str] = set()

    def flush() -> None:
        nonlocal run
        if run:
            covered.update(_compose_number_run(run))
            run = []

    for raw in WORD_RE.findall(text):
        word = _fold_word(raw)
        for part in word.split("-"):
            if part in _WORD_CONNECTORS:
                continue
            if part in _WORD_NUMBER_INDEX:
                run.append(_WORD_NUMBER_INDEX[part])
            elif part in _WORD_POINT:
                run.append(None)
            else:
                flush()
                break
        else:
            continue
        # Слово целиком не числовое — цепочка до него кончилась.
    flush()
    return covered


def _count_number_words(number: str, text: str) -> int:
    """Сколько раз число уже записано словами (по формам NUMBER_WORDS)."""
    forms = NUMBER_WORDS.get(number)
    if not forms:
        return 0
    words = [_fold_word(word) for word in WORD_RE.findall(text)]
    folded_text = " ".join(_fold_word(text).split())
    count = 0
    for form in forms:
        form = _fold_word(form)
        if " " in form:
            count += len(re.findall(rf"(?<!\w){re.escape(form)}(?!\w)", folded_text))
            continue
        for word in words:
            if word == form or (len(form) >= 4 and word.startswith(form)):
                count += 1
    return count


def _time_matches_minutes(token: str, numbers: Counter) -> bool:
    """То же мгновение при смене формата: «Around 5:40» → «около 17:40»."""
    minute = token[4:6]
    hour = int(token[1:3])
    candidates = {hour}
    if hour >= 13:
        candidates.add(hour - 12)
    elif hour >= 1:
        candidates.add(hour + 12)
    return any(
        number.startswith("@")
        and number[4:6] == minute
        and int(number[1:3]) in candidates
        for number in numbers
        if number.startswith("@")
    )


def _time_in_source(token: str, source: str, source_numbers: Counter) -> bool:
    """Время из перевода восстановимо из исходника.

    Час берётся цифрой, словом, «5pm» или «0817hrs»; минуты — словами или
    полным временем в исходнике. «5:00» покрывается одним часом: минуты
    круглые, менять нечего.
    """
    if _time_matches_minutes(token, source_numbers):
        return True
    hour_text, minute = token[1:].split(":")
    hour = int(hour_text)
    # Военное время одним куском: «0817hrs» → «08:17» — и час, и минуты уже там.
    if re.search(rf"(?<![0-9]){hour_text}{minute}(?=[A-Za-z])", source):
        return True
    # Час и минуты, произнесённые словами: «oh-three-twenty-nine» → 03:29,
    # «twenty-two hundred hours» → 22:00.
    cover = _word_number_strings(source)
    candidates = {hour}
    if hour >= 13:
        candidates.add(hour - 12)
    elif hour >= 1:
        candidates.add(hour + 12)
    hour_ok = any(
        source_numbers.get(str(candidate))
        or _number_in_words(str(candidate), source)
        or str(candidate) in cover
        for candidate in candidates
    ) or any(
        re.search(rf"(?<![0-9]){candidate:02d}(?=[ap])", source, re.IGNORECASE)
        for candidate in candidates
    )
    if not hour_ok:
        return False
    if minute == "00":
        return True
    # Минуты словами или составом: «oh-one fifty-five» → «01:55».
    return _count_number_words(str(int(minute)), source) > 0 or str(int(minute)) in cover


ORDINAL_SUFFIX_RE = re.compile(
    r"-(?:й|я|е|ю|го|му|м|х|ми|ой|ей|ым|им|ых|ом|ем|ої|ій|их|ого|ому)\b"
)
MONTH_SUFFIX_RE = re.compile(
    r"\s*(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|"
    r"октября|ноября|декабря|січня|лютого|березня|квітня|травня|червня|"
    r"липня|серпня|вересня|жовтня|листопада|грудня)\b"
)


def _round_hour_in_source(number: str, source_entries: list[tuple[str, int]]) -> bool:
    """Час круглого времени: «At 3:00» → «в 3 часа». Цифра — это час из исходника.

    Годится только круглый час: «At 3:07» → «в 3 часа» теряло бы минуты —
    их ловит `_missing_numbers` как пропавшее время.
    """
    if len(number) > 2 or not number.isdigit():
        return False
    hour = int(number)
    candidates = {hour}
    if hour >= 13:
        candidates.add(hour - 12)
    elif hour >= 1:
        candidates.add(hour + 12)
    return any(
        token.startswith("@") and token[4:6] == "00" and int(token[1:3]) in candidates
        for token, _ in source_entries
        if token.startswith("@")
    )


def _extra_numbers(source: str, target: str) -> list[str]:
    """Числа в переводе, которых исходник не объясняет.

    Обратная сторона `_missing_numbers`: там исчезнувшая цифра, здесь
    появившаяся. Многократные появления считаются поштучно — одно лишнее «2»
    при двух исходных не должно гаситься тем, что слово «два» уже нашлось.
    """
    source_entries = _number_entries(source)
    source_numbers = Counter(token for token, _ in source_entries)
    target_entries = _number_entries(target)
    target_numbers = Counter(token for token, _ in target_entries)
    source_word_cover = _word_number_strings(source)
    source_decimal_parts = {
        piece
        for token, _ in source_entries
        if "." in token
        for piece in token.partition(".")[::2]
    }
    extra: list[str] = []
    for number, count in target_numbers.items():
        surplus = count - source_numbers.get(number, 0)
        if surplus <= 0:
            continue
        if number.startswith("@"):
            if _time_in_source(number, source, source_numbers):
                continue
            extra.extend([number] * surplus)
            continue
        if _round_hour_in_source(number, source_entries):
            surplus -= 1
            if surplus <= 0:
                continue
        # Порядковая форма («7-й») и дата словами («5 декабря») в переводе:
        # исходные «7th» и «5 December» токенами не становятся, а цифра в
        # переводе обязательна.
        surplus -= sum(
            1 for token, end in target_entries
            if token == number and ORDINAL_SUFFIX_RE.match(target, end)
        )
        if surplus > 0:
            surplus -= sum(
                1 for token, end in target_entries
                if token == number and MONTH_SUFFIX_RE.match(target, end)
            )
        if surplus > 0:
            # Исходник держал цифру при слове или в составном термине
            # («9mm», «22-square-meter», «911-occurrence», «48.6M»):
            # токеном она не стала, а перевод число сохранил.
            raw = re.escape(number)
            surplus -= min(
                surplus,
                len(
                    re.findall(
                        rf"(?<![0-9]){raw}(?=(?:-[A-Za-z])|[A-Za-z])", source
                    )
                ),
            )
        if surplus > 0 and number in source_decimal_parts:
            # Дробь разъехалась на целое и остаток: «$34.62» → «34 доллара 62 цента».
            surplus -= 1
        if surplus > 0:
            surplus -= max(
                _count_number_words(number, source),
                1 if number in source_word_cover else 0,
            )
        if surplus > 0:
            # «in ’68» → «в 1968 году»: сокращённый апострофом год остаётся
            # тем же годом, только в полном виде.
            if len(number) == 4 and number[:2] in {"18", "19", "20"}:
                if re.search(rf"[’']{number[2:]}(?![0-9])", source):
                    surplus -= 1
        if surplus > 0:
            extra.extend([number] * surplus)
    return extra


def _missing_numbers(source: str, target: str) -> list[str]:
    source_numbers = Counter(_number_tokens(source))
    target_numbers = Counter(_number_tokens(target))
    target_words = _word_number_strings(target)
    missing: list[str] = []
    for number, count in source_numbers.items():
        deficit = count - target_numbers.get(number, 0)
        if deficit <= 0:
            continue
        if number.startswith("@"):
            # Круглые часы можно назвать словом («at 5:00 p.m.» → «о пятом»),
            # то же мгновение — сменой формата («5:40» → «17:40»).
            if _time_without_minutes(number, target, target_numbers) or _time_matches_minutes(
                number, target_numbers
            ):
                continue
        else:
            # Словесная форма и составные слова покрывают одно и то же вхождение:
            # «два» — это и форма NUMBER_WORDS, и одиночная единица композита.
            # Берём максимум, а не сумму — иначе «два» гасило бы лишнюю цифру.
            covered = max(
                _count_number_words(number, target),
                1 if number in target_words else 0,
            )
            deficit -= covered
            if deficit > 0 and "." in number:
                # Дробь разъехалась на целое и остаток: «$34.62» →
                # «34 доллара 62 цента» — обе части на месте.
                integer, _, fraction = number.partition(".")
                if target_numbers.get(integer) and target_numbers.get(fraction):
                    deficit -= 1
            if deficit > 0 and _elided_century_year(number, source, target_numbers):
                continue
        if deficit > 0:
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
    """Слова перевода термина, свёрнутые так же, как текст блока.

    Дефисное название («Звезда-Цель») распадается на части: в русском у таких
    слов склоняются обе половинки («звезды-цели»), а целый токен ни в одном
    падеже не совпадёт. Короткие части составного слова («Форт» в
    «Форт-Юкон») отбрасываются — иначе предлог или междометие засчитывались бы
    за часть имени; одиночное короткое слово остаётся требоваться («ТВ»).
    """
    roots: list[str] = []
    for word in WORD_RE.findall(translation):
        folded = _fold_word(word)
        parts = [part for part in folded.split("-") if len(part) >= 3]
        roots.extend(parts or [folded])
    return roots


# Падежные окончания, которыми перевод термина считается стоящим в тексте.
# Прежнее правило — совпадение по первым четырём буквам — для короткого имени
# и есть всё слово, а русский меняет именно конец: «мама» не находилась в
# «маме», «Илай» — в «Илая», «Таша» — в «Таши». Аудит писал «в переводе нет»
# про форму того же слова: на Mazywood замечаний по глоссарию было 859, с
# таблицей стало 467, на Crone 206 → 98, по шести книгам библиотеки
# 2171 → 1643. Поэтому кириллическое слово ищется своим началом плюс окончанием
# своего класса — и только своим: стебель не укорачивается, иначе «негр»
# находился бы в «него», а «Винчестер» в «винтовке»; такая подмена молча
# спрятала бы настоящий пропуск. Три закрытых исключения — тоже про форму, а не
# про другое слово: у слова на -ец беглая «е» выпадает или становится «ь»
# («отец» → «отца», «неандерталец» → «неандертальца»), имя на -ос теряет
# окончание («Христос» → «Христа»), а в родительном множественного после
# шипящих и «к» выпадает гласная («перчатки» → «перчаток»). Полностью
# неправильные склонения («мать» → «матери», «человек» → «люди») в таблицу не
# влезают и остаются замечаниями: честно шуметь лучше, чем тащить в проект
# морфологический анализатор.
_ENDINGS = {
    "а": ("а", "ы", "и", "е", "у", "ю", "ой", "ей", "ам", "ами", "ах"),
    "я": ("я", "и", "е", "ю", "ей", "ой", "ям", "ями", "ях"),
    "ь": ("ь", "я", "ю", "ем", "ей", "и", "е", "ям", "ями", "ях"),
    "й": ("й", "я", "ю", "ем", "е", "и", "ев", "ов", "ам", "ами", "ах"),
    # «Бермуды»/«Новаки» — множественное от имени: падеж лепится к основе без
    # окончательной «ы»/«и». «Ясли» живут в том же разряде.
    "ы": ("", "а", "у", "ом", "ем", "е", "ы", "ов", "ев", "ок", "ам", "ами", "ах",
          "их", "ыми"),
    "и": ("", "а", "у", "ом", "ем", "е", "и", "ы", "ов", "ев", "ей", "ий", "ок",
          "ам", "ами", "ах", "ям", "ями", "ях", "их", "ыми", "им"),
    "согл": ("", "а", "у", "ом", "ем", "е", "ы", "и", "ов", "ев", "ам", "ами", "ах"),
    "ср": ("о", "е", "а", "у", "ю", "ом", "ем", "ы", "и", "ий", "я", "ов", "ев",
           "ья", "ам", "ами", "ах", "ям", "ями", "ях"),
    "прил": ("ого", "его", "ому", "ему", "ыми", "ими", "ых", "их", "ым", "им",
             "ый", "ий", "ая", "яя", "ое", "ее", "ие", "ые", "ой", "ей", "ую",
             "юю", "ом", "ем"),
}
# Прилагательное и множественное на «-ые»/«-ие»: у них падеж тоже меняется в
# конце («родной мир» → «родного мира», «латексные перчатки» → «латексных
# перчаток»), и без этого термина «Родной мир» не находилось ни в одном
# косвенном падеже.
_ADJ_TAILS = ("ый", "ий", "ая", "яя", "ое", "ее", "ие", "ые", "ой", "ей")
# Не склоняются только «у» и «э» («меню», «шоссе»): на «о» и «е» стоят и
# нерусские слова, и русский средний род, у которого падеж есть («колесо» →
# «колеса»). Для нерусского лишние варианты просто никогда не находятся.
_INDECLINABLE = "уэ"
_FLEETING = ("ец",)  # беглая «е»: «отец» → «отца», «неандерталец» → «неандертальца»
_GREEK = "ос"  # имя на -ос теряет окончание: «Христос» → «Христа»
_THROAT = "кцчгхшщж"  # после них выпадает гласная: «перчатки» → «перчаток»


@lru_cache(maxsize=8192)
def _word_matcher(word: str) -> re.Pattern[str]:
    """Искатель одной формы слова: имя своё или его падежный вариант.

    Термины повторяются от блока к блоку (на Mazywood — 8673 сверки на 295
    терминов), а дорогая здесь именно компиляция, поэтому паттерны на слово
    держатся в кеше.
    """
    if not CYRILLIC_RE.search(word) or len(word) < 3:
        # Латиницу («RAV», «DVD») и короткие слова не склоняем: у них нет
        # окончания, которое можно приписать, и «а» не должно находить «автор».
        boundary = r"(?!\w)" if len(word) < 3 else ""
        return re.compile(rf"(?<!\w){re.escape(word)}{boundary}")
    if word[-2:] in _ADJ_TAILS:
        stem, endings = word[:-2], _ENDINGS["прил"]
    elif word[-1] in _INDECLINABLE:
        stem, endings = word, ("",)
    elif word[-1] in "ое" and len(word) > 3:
        # Средний род («колесо», «озеро») и нерусское слово на гласную: у
        # первого падеж есть, у второго лишние варианты просто не находятся.
        stem, endings = word[:-1], _ENDINGS["ср"]
    elif word[-1] in _ENDINGS:
        stem, endings = word[:-1], _ENDINGS[word[-1]]
    else:
        stem, endings = word, _ENDINGS["согл"]
    forms = {stem + ending for ending in endings}
    if stem and stem[-1] in _THROAT:
        forms |= {stem[:-1] + ending for ending in ("ок", "ек")}
    if word[-2:] in _FLEETING:
        for base in (word[:-2] + "ц", word[:-2] + "ьц"):
            forms |= {base + ending for ending in _ENDINGS["согл"] if ending}
    if word[-2:] == _GREEK and len(word) > 4:
        forms |= {word[:-2] + ending for ending in _ENDINGS["согл"] if ending}
    alternation = "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))
    # Правая граница обязательна: без неё «мать» искалась в «материале», а
    # «мама» — в «мамино», то есть там, где термина нет.
    return re.compile(rf"(?<!\w)(?:{alternation})(?!\w)")


def _translation_present(translation: str, target: str) -> bool:
    """Перевод термина стоит в тексте: каждое значимое слово собой или формой.

    «дозиметр контроля» засчитывается только когда найдены и «дозиметр», и
    «контроль» — иначе рядом стоящий «контроль реактора» легализовал бы
    пропущенное слово. Падеж не мешает: «маяк» находится и в «маяка», потому
    что форма слова входит в его окончание (`_word_matcher`).
    """
    normalized = _fold_word(target)
    return all(_word_matcher(root).search(normalized) for root in _roots(translation))


def _alias_groups(memory: BookMemory | None) -> dict[str, tuple[str, ...]]:
    """Варианты написания одной личности: ключ — свёрнутый перевод, значение — остальные.

    Персонажи связываются алиасами в обе стороны: «Mazelle» с алиасом «Mazy» и
    «Mazy» с алиасом «Mazelle» — одна девочка, у которой память записала два
    имени и два перевода. Без этой группы каждый законный вариант («Мэйзи» там,
    где ждали «Мазель») падает в промахи: на библиотеке из 40 книг это 1433
    замечаний из 8313.
    """
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def keys(character: Character) -> tuple[str, ...]:
        return (character.name.casefold(), *(alias.casefold() for alias in character.aliases or ()))

    characters = [item for item in (memory.characters if memory else []) if item.translation]
    for character in characters:
        names = keys(character)
        for alias in names[1:]:
            parent[root(names[0])] = root(alias)
    by_group: dict[str, set[str]] = {}
    for character in characters:
        for key in keys(character):
            by_group.setdefault(root(key), set()).add(character.translation)
    variants: dict[str, set[str]] = {}
    for translations in by_group.values():
        if len(translations) < 2:
            continue
        for value in translations:
            variants.setdefault(_fold_word(value), set()).update(translations - {value})
    return {key: tuple(sorted(items)) for key, items in variants.items()}


class _GlossaryIndex:
    def __init__(self, memory: BookMemory | None, terms: dict[str, str] | None = None) -> None:
        self.entries: dict[str, tuple[str, str, str]] = {}
        for character in memory.characters if memory else []:
            if character.translation:
                self.entries.setdefault(
                    character.name.casefold(),
                    (character.name, character.translation, "character"),
                )
                for alias in character.aliases or ():
                    self.entries.setdefault(
                        alias.casefold(),
                        (alias, character.translation, "character"),
                    )
        for term in memory.terms if memory else []:
            if term.translation:
                self.entries.setdefault(
                    term.original.casefold(),
                    (term.original, term.translation, term.kind or "term"),
                )
        for original, translation in (terms or {}).items():
            self.entries.setdefault(
                original.casefold(), (original, translation, "term")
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
        self.variants = _alias_groups(memory)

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
            stat = self.stats_by_key[original.casefold()]
            stat.mentioned += 1
            if _translation_present(translation, target):
                stat.matched += 1
                continue
            other = next(
                (
                    value
                    for value in self.variants.get(_fold_word(translation), ())
                    if _translation_present(value, target)
                ),
                "",
            )
            if other:
                stat.renamed += 1
                detail = (
                    f"{original} → ожидалось «{translation}», "
                    f"в переводе названо иначе: «{other}»"
                )
                kind = VARIANT_KIND
            else:
                detail = f"{original} → ожидалось «{translation}», в переводе нет"
                kind = "глоссарий"
            report.findings.append(
                Finding(
                    chapter=chapter,
                    block=block,
                    kind=kind,
                    detail=detail,
                    severity="warning",
                    source=_snippet(source),
                    target=_snippet(target),
                )
            )

    def stats(self) -> list[GlossaryStat]:
        values = [stat for stat in self.stats_by_key.values() if stat.mentioned]
        values.sort(
            key=lambda stat: (
                -(stat.missed + stat.renamed),
                -stat.mentioned,
                stat.original.casefold(),
            )
        )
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
        renamed = report.glossary_renamed
        lines.append(
            f"Глоссарий: упоминаний {report.glossary_mentioned}, "
            f"покрытие {report.glossary_coverage:.1%}"
            + (f", названо иначе {renamed}" if renamed else "")
        )
    if report.semantic:
        semantic = report.semantic
        lines.append(
            f"Смысл: пар {semantic['pairs']}, без ответа {semantic['unknown']}, "
            f"ошибок запроса {semantic['errors']}, покрытие {semantic['coverage']:.1%}"
            + ("" if semantic["complete"] else " — проверка неполная")
        )
    # Ошибки показываются раньше предупреждений, порядок внутри групп прежний.
    examples = sorted(report.findings, key=lambda finding: finding.severity != "error")
    for finding in examples[:max_examples]:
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
        noisy = [stat for stat in report.glossary if stat.missed or stat.renamed][:10]
        if noisy:
            lines.append("Глоссарий, худшие совпадения:")
            for stat in noisy:
                lines.append(
                    f"  {stat.original} → «{stat.translation}»: "
                    f"{stat.matched}/{stat.mentioned}"
                    + (f", названо иначе {stat.renamed}" if stat.renamed else "")
                )
    return "\n".join(lines)
