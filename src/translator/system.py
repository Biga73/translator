"""Разбор машины, на которой запускается программа, и подбор профиля под неё.

Анализатор только смотрит и предлагает: ничего не качает, конфиг не правит.
Единственный источник данных о VRAM профиля — ключ `vram` в `configs/default.yaml`
(измеренный пик), поэтому новая модель попадает в подбор сама, без правок кода.

GPU ищется через `nvidia-smi`: второй зависимости у проекта нет, а на машине без
NVIDIA анализатор честно говорит, что карты не нашёл.
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass

from .config import PROJECT_ROOT, Config

GIB = 1024 ** 3
# Свободного диска меньше этого — предупреждение: полный набор весов может не влезть.
DISK_WARN_GIB = 20.0
RAM_WARN_GIB = 16.0


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


@dataclass
class Machine:
    """Что нашлось на машине: всё опционально, отсутствующее — None или пусто."""

    os_line: str
    python: str
    gpus: list[tuple[str, float]]
    ram_gib: float | None
    cpu_count: int
    disk_free_gib: float
    disk_root: str

    @property
    def vram_gib(self) -> float:
        """Память самой большой карты: проект грузит одну модель в один процесс."""
        return max((vram for _, vram in self.gpus), default=0.0)


@dataclass
class Fit:
    """Профиль против VRAM машины."""

    name: str
    required: float | None
    fits: bool
    note: str
    role: str  # 'перевод', 'глоссарий', 'перевод, глоссарий' или ''


def read_machine() -> Machine:
    """Собрать факты о машине. Ни одного запроса наружу."""
    usage = shutil.disk_usage(PROJECT_ROOT)
    return Machine(
        os_line=_os_line(),
        python=".".join(str(part) for part in sys.version_info[:3]),
        gpus=_nvidia_gpus(),
        ram_gib=_ram_gib(),
        cpu_count=os.cpu_count() or 0,
        disk_free_gib=usage.free / GIB,
        disk_root=PROJECT_ROOT.drive.rstrip(":") or PROJECT_ROOT.anchor,
    )


def _os_line() -> str:
    name = platform.system() or "неизвестно"
    version = platform.version()
    bits = "x64" if sys.maxsize > 2 ** 32 else "x32"
    detail = f"{name} {version} {bits}" if version else f"{name} {bits}"
    return detail.strip()


def _nvidia_gpus() -> list[tuple[str, float]]:
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if done.returncode != 0:
        return []
    gpus: list[tuple[str, float]] = []
    for line in done.stdout.splitlines():
        name, _, total = line.partition(",")
        try:
            gpus.append((name.strip(), float(total.strip()) / 1024))
        except ValueError:
            continue
    return gpus


def _ram_gib() -> float | None:
    """Полный объём RAM; вне Windows или без доступа — None."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    try:
        ok = windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    except OSError:
        return None
    if not ok:
        return None
    return status.ullTotalPhys / GIB


def profile_vram(cfg: Config, name: str) -> float | None:
    """Измеренный пик VRAM профиля; нет ключа или он не положительное конечное число — None."""
    profile = (cfg.models or {}).get(name)
    if not isinstance(profile, dict):
        return None
    try:
        value = float(profile.get("vram"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _vram_note(cfg: Config, name: str) -> str:
    """Откуда цифра vram, если профиль это объясняет: оценка не выдаётся за замер."""
    profile = (cfg.models or {}).get(name)
    if isinstance(profile, dict):
        return str(profile.get("vram_note") or "").strip()
    return ""


def rank(cfg: Config, machine: Machine) -> list[Fit]:
    """Все профили против VRAM машины, от самого требовательного к самому лёгкому.

    Сравнение — с полным объёмом карты: пик из профиля измерен под реальной
    нагрузкой, а свободная память в момент перевода другая, поэтому она и не
    называется свободной.
    """
    roles = {"перевод": cfg.model, "глоссарий": cfg.glossary_model}
    names = sorted((cfg.models or {}), key=lambda name: -(profile_vram(cfg, name) or 0.0))
    fits: list[Fit] = []
    for name in names:
        required = profile_vram(cfg, name)
        role = ", ".join(role for role, owner in roles.items() if owner == name)
        if required is None:
            note = "VRAM не определён — ключ vram в профиле"
            verdict = False
        elif machine.vram_gib <= 0:
            note = f"нужно {required:.1f} ГиБ, GPU не найден"
            verdict = False
        elif machine.vram_gib >= required:
            spare = machine.vram_gib - required
            note = f"нужно {required:.1f} ГиБ, у карты {machine.vram_gib:.1f}" + (
                f" (впритык, запас {spare:.1f})" if spare < 1.0 else ""
            )
            verdict = True
        else:
            note = f"нужно {required:.1f} ГиБ, у карты {machine.vram_gib:.1f} — не влезает"
            verdict = False
        provenance = _vram_note(cfg, name)
        if provenance and required is not None:
            note = f"{note} ({provenance})"
        fits.append(Fit(name=name, required=required, fits=verdict, note=note, role=role))
    return fits


def _lightest(fits: list[Fit]) -> str | None:
    """Самая лёгкая ступень из реестра: у неё единственный шанс — CPU."""
    known = [fit for fit in fits if fit.required is not None]
    if not known:
        return None
    return min(known, key=lambda fit: fit.required).name


def suggest(cfg: Config, machine: Machine) -> dict:
    """Что качать: профиль перевода, профиль глоссария и предупреждения.

    Переводом считается самый требовательный профиль, который влезает: качество
    растёт с размером. Глоссарий — тот, что задан в конфиге, а если он не влезает,
    тот же профиль перевода. Карты нет вовсе — самая лёгкая ступень, с честным
    предупреждением про CPU; карта есть, но не влезает ни один профиль — то же
    предупреждение про выгрузку слоёв.
    """
    fits = rank(cfg, machine)
    usable = [fit for fit in fits if fit.fits]
    warnings: list[str] = []

    translation = next((fit.name for fit in usable if fit.role != "глоссарий"), None)
    if translation is None:
        translation = usable[0].name if usable else _lightest(fits)

    glossary = cfg.glossary_model if cfg.glossary_model in {fit.name for fit in usable} else translation

    if machine.vram_gib <= 0:
        warnings.append(
            "GPU не найден: перевод пойдёт на CPU и будет медленным; "
            f"минимальная ступень — {translation or 'профиль не задан'}"
        )
    elif not usable and translation is not None:
        warnings.append(
            f"в {machine.vram_gib:.1f} ГиБ не влезает ни один профиль — '{translation}' "
            f"будет выгружать слои на CPU и работать медленно"
        )
    if machine.ram_gib is not None and machine.ram_gib < RAM_WARN_GIB:
        warnings.append(f"RAM {machine.ram_gib:.0f} ГиБ — меньше рекомендуемых {RAM_WARN_GIB:.0f} ГиБ")
    if machine.disk_free_gib < DISK_WARN_GIB:
        warnings.append(f"свободного диска {machine.disk_free_gib:.0f} ГиБ — весам может не хватить")
    if sys.version_info < (3, 11):
        warnings.append(f"Python {machine.python} — нужен 3.11 или новее")
    if cfg.glossary_model and cfg.glossary_model not in {fit.name for fit in usable}:
        warnings.append(
            f"glossary_model '{cfg.glossary_model}' в эту карту не влезает — "
            f"поставьте glossary_model: {glossary or 'не подошло ни одно'}"
        )
    if translation and cfg.model != translation:
        warnings.append(f"model '{cfg.model}' не подходит — поставьте model: {translation}")

    return {
        "fits": fits,
        "translation": translation,
        "glossary": glossary,
        "warnings": warnings,
    }


def _cores(count: int) -> str:
    if count % 10 == 1 and count % 100 != 11:
        return "ядро"
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return "ядра"
    return "ядер"


def machine_lines(machine: Machine) -> list[str]:
    """Строки разбора машины для вывода."""
    lines = [f"ОС: {machine.os_line}"]
    fits_python = sys.version_info >= (3, 11)
    lines.append(f"Python: {machine.python}" + (" — годится" if fits_python else " — нужен 3.11+"))
    if machine.gpus:
        for name, vram in machine.gpus:
            lines.append(f"GPU: {name} — {vram:.1f} ГиБ VRAM")
    else:
        lines.append("GPU: NVIDIA не найдена (nvidia-smi не отвечает)")
    lines.append(
        f"RAM: {machine.ram_gib:.1f} ГиБ" if machine.ram_gib is not None else "RAM: не определена"
    )
    lines.append(f"CPU: {machine.cpu_count} {_cores(machine.cpu_count)} (логических)")
    lines.append(f"Диск {machine.disk_root}: свободно {machine.disk_free_gib:.1f} ГиБ")
    return lines