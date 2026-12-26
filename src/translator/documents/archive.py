"""Ресурсные границы входных архивов и единый разбор XML книги.

Книга — файл с чужого диска: zip-бомба (гигабайты нулей в маленьком архиве)
или архив из сотен тысяч частей исчерпали бы память раньше первой
информативной ошибки. Границы проверяются по метаданным центрального
каталога, до чтения содержимого: законной книге браться неоткуда, бомба
видна по объявленному размеру и коэффициенту сжатия. Части нигде не
распаковываются на диск, поэтому вложенный архив остаётся байтовым куском
внутри части и не раскрывается рекурсивно.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from lxml import etree

MAX_ENTRIES = 8192
MAX_UNCOMPRESSED = 2 * 1024 * 1024 * 1024
MAX_RATIO = 200
# Мелкие части живут с причудливыми коэффициентами: ниже порога сверка не ходит.
RATIO_SAMPLE = 64 * 1024


def check_zip_archive(path: str | Path, kind: str) -> None:
    """Метаданные zip до чтения: число частей, дубликаты, размер, коэффициенты.

    Ошибка называет формат (`kind`) — сообщение одинаково информативно
    и для EPUB, и для DOCX.
    """
    name = Path(path).name
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{name}: {kind} — не zip-архив") from exc
    if len(infos) > MAX_ENTRIES:
        raise ValueError(f"{name}: частей {len(infos)}, лимит {MAX_ENTRIES}")
    seen: set[str] = set()
    total = 0
    for info in infos:
        if info.filename in seen:
            raise ValueError(f"{name}: в архиве две части {info.filename}")
        seen.add(info.filename)
        total += info.file_size
        if info.compress_size and info.file_size > RATIO_SAMPLE:
            if info.file_size / info.compress_size > MAX_RATIO:
                raise ValueError(
                    f"{name}: часть {info.filename} объявляет {info.file_size} байт, "
                    f"сжатых до {info.compress_size} — коэффициент выше {MAX_RATIO}"
                )
    if total > MAX_UNCOMPRESSED:
        raise ValueError(
            f"{name}: суммарный размер частей {total} байт больше {MAX_UNCOMPRESSED}"
        )


def parse_xml(data: bytes) -> etree._Element:
    """Единый разбор XML книги: сущности не раскрываются, сеть не читается.

    `resolve_entities=False` держит сущности из DTD как узлы — их миллиардное
    разворачивание не начинается; предопределённые `&amp;` и подобные
    разбираются самим парсером и до текста доходят как раньше.
    """
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    return etree.fromstring(data, parser)
