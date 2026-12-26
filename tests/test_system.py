"""Разбор машины и подбор ступени: VRAM из конфига против карты, предупреждения, `doctor`.

Наружу ни одного запроса: `nvidia-smi` подменяется заглушкой, RAM — объектом без
windll. Диск и Python берутся как есть, поэтому проверки про них только о формулировках.
"""

from __future__ import annotations

import types
from pathlib import Path

import yaml

import translator.system as system
from translator.cli import main
from translator.config import Config
from translator.system import Machine, profile_vram, rank, suggest
from translator.weights import collect

TIERS = {
    "big": {"file": "models/big.gguf", "source": "repo/big", "vram": 23.1, "ctx": 4096, "parallel": 3},
    "mid": {"file": "models/mid.gguf", "source": "repo/mid", "vram": 8.6, "ctx": 4096, "parallel": 2},
    "light": {"file": "models/light.gguf", "source": "repo/light", "vram": 2.9, "ctx": 4096, "parallel": 3},
}


def make_config(**overrides) -> Config:
    data = {
        "model": "big",
        "glossary_model": "big",
        "models": {name: dict(profile) for name, profile in TIERS.items()},
    }
    data.update(overrides)
    return Config(**data)


def make_machine(vram: float = 24.0, *, ram: float | None = 32.0, disk: float = 400.0) -> Machine:
    gpus = [("NVIDIA GeForce RTX 3090", vram)] if vram > 0 else []
    return Machine(
        os_line="Windows 10 10.0.26200 x64",
        python="3.11.9",
        gpus=gpus,
        ram_gib=ram,
        cpu_count=16,
        disk_free_gib=disk,
        disk_root="D",
    )


def registry(tmp_path, *, present=("big",), llama=True, blind=False) -> str:
    """Конфиг-файл с тремя ступенями; файлы ступеней из `present` лежат на диске.

    `blind` убирает ключ `vram` — реестр, по которому подбор невозможен.
    """
    models = {name: {**profile, "file": str(tmp_path / profile["file"])} for name, profile in TIERS.items()}
    if blind:
        for profile in models.values():
            profile.pop("vram", None)
    data = {
        "llama_bin": str(tmp_path / "bin" / "llama-server.exe"),
        "llama_port": 9099,
        "model": "big",
        "glossary_model": "big",
        "models": models,
        "models_dir": str(tmp_path / "download"),
        "llama_release": "b12974",
        "tm_path": str(tmp_path / "tm.sqlite3"),
    }
    for name in present:
        path = Path(models[name]["file"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"GGUF" + bytes(2048))
    if llama:
        (tmp_path / "bin").mkdir(exist_ok=True)
        (tmp_path / "bin" / "llama-server.exe").write_bytes(b"MZ" + bytes(2048))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return str(path)


# --- факты о машине ----------------------------------------------------------


def test_nvidia_gpus_reads_the_query_output(monkeypatch):
    class Done:
        returncode = 0
        stdout = "NVIDIA GeForce RTX 3090, 24576\nNVIDIA GeForce RTX 3060, 12288\n"

    monkeypatch.setattr(system.subprocess, "run", lambda *a, **k: Done())
    assert system._nvidia_gpus() == [("NVIDIA GeForce RTX 3090", 24.0), ("NVIDIA GeForce RTX 3060", 12.0)]


def test_nvidia_gpus_is_empty_without_the_tool(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("nvidia-smi нет")

    monkeypatch.setattr(system.subprocess, "run", boom)
    assert system._nvidia_gpus() == []

    class Done:
        returncode = 2
        stdout = ""

    monkeypatch.setattr(system.subprocess, "run", lambda *a, **k: Done())
    assert system._nvidia_gpus() == []


def test_nvidia_gpus_skips_unparsable_lines(monkeypatch):
    class Done:
        returncode = 0
        stdout = "GPU 0, [N/A]\nRTX 3090, 24576\n"

    monkeypatch.setattr(system.subprocess, "run", lambda *a, **k: Done())
    assert system._nvidia_gpus() == [("RTX 3090", 24.0)]


def test_ram_is_none_when_the_call_is_not_available(monkeypatch):
    monkeypatch.setattr(system, "ctypes", types.SimpleNamespace())
    assert system._ram_gib() is None


def test_the_largest_card_decides():
    assert make_machine(vram=24.0).vram_gib == 24.0
    assert make_machine(vram=0).vram_gib == 0.0


def test_machine_lines_name_what_was_found():
    lines = system.machine_lines(make_machine())
    assert any("RTX 3090" in line and "24.0 ГиБ" in line for line in lines)
    assert any(line.startswith("RAM: 32.0") for line in lines)
    assert any(line.startswith("Диск D:") for line in lines)
    assert any(line.startswith("CPU: 16 ядер") for line in lines)

    quiet = system.machine_lines(make_machine(vram=0, ram=None))
    assert any("NVIDIA не найдена" in line for line in quiet)
    assert any(line == "RAM: не определена" for line in quiet)


def test_cores_agrees_with_the_number():
    counts = [1, 2, 5, 11, 12, 21, 22, 25]
    assert [system._cores(count) for count in counts] == [
        "ядро", "ядра", "ядер", "ядер", "ядер", "ядро", "ядра", "ядер",
    ]


# --- ключ vram в профиле -----------------------------------------------------


def test_profile_vram_reads_the_config_key():
    cfg = make_config()
    assert profile_vram(cfg, "big") == 23.1
    assert profile_vram(cfg, "light") == 2.9


def test_profile_vram_is_none_when_the_key_is_missing_or_junk():
    cfg = make_config(
        models={
            "plain": {"file": "a.gguf"},
            "junk": {"vram": "много"},
            "list": 5,
            "neg": {"vram": -3.0},
            "nan": {"vram": float("nan")},
            "inf": {"vram": float("inf")},
        }
    )
    assert profile_vram(cfg, "plain") is None
    assert profile_vram(cfg, "junk") is None
    assert profile_vram(cfg, "list") is None
    assert profile_vram(cfg, "neg") is None
    assert profile_vram(cfg, "nan") is None
    assert profile_vram(cfg, "inf") is None
    assert profile_vram(cfg, "нет") is None


# --- подбор ступени ----------------------------------------------------------


def test_rank_sorts_by_vram_and_marks_the_roles():
    fits = rank(make_config(), make_machine())
    assert [fit.name for fit in fits] == ["big", "mid", "light"]
    # big и перевод, и глоссарий: роль перечисляет обе, а не выбирает одну.
    assert [fit.role for fit in fits] == ["перевод, глоссарий", "", ""]
    assert fits[0].required == 23.1 and fits[2].required == 2.9


def test_rank_marks_a_tight_fit():
    fits = {fit.name: fit for fit in rank(make_config(), make_machine(vram=24.0))}
    assert fits["big"].fits and "впритык" in fits["big"].note
    assert fits["mid"].fits and "впритык" not in fits["mid"].note


def test_rank_rejects_what_does_not_fit():
    fits = {fit.name: fit for fit in rank(make_config(), make_machine(vram=12.0))}
    assert not fits["big"].fits and "не влезает" in fits["big"].note
    assert fits["mid"].fits and fits["light"].fits


def test_rank_without_a_gpu_and_without_the_vram_key():
    cfg = make_config()
    cfg.models["blind"] = {"file": "models/blind.gguf", "source": "repo/blind"}
    fits = {fit.name: fit for fit in rank(cfg, make_machine(vram=0))}
    assert not fits["big"].fits and "GPU не найден" in fits["big"].note
    assert not fits["blind"].fits and "VRAM не определён" in fits["blind"].note


def test_rank_treats_a_nonfinite_vram_as_unknown():
    cfg = make_config(models={"nan": {"file": "models/nan.gguf", "vram": float("nan")}})
    fits = rank(cfg, make_machine())
    assert not fits[0].fits and "VRAM не определён" in fits[0].note


def test_rank_shows_the_vram_provenance():
    """Оценка (замер на другой конфигурации) не выдаётся за подтверждённый пик."""
    cfg = make_config()
    cfg.models["mid"] = {**cfg.models["mid"], "vram_note": "снят на Ollama, не проверялся"}
    fits = {fit.name: fit for fit in rank(cfg, make_machine())}
    assert "снят на Ollama" in fits["mid"].note
    assert "снят на Ollama" not in fits["big"].note


def test_suggest_on_a_24gb_card_keeps_the_config():
    result = suggest(make_config(), make_machine(vram=24.0))
    assert result["translation"] == "big"
    assert result["glossary"] == "big"
    assert result["warnings"] == []


def test_suggest_on_a_mid_card_moves_both_roles_down():
    result = suggest(make_config(), make_machine(vram=12.0))
    assert result["translation"] == "mid"
    assert result["glossary"] == "mid"
    assert any("model: mid" in item for item in result["warnings"])
    assert any("glossary_model: mid" in item for item in result["warnings"])


def test_suggest_on_a_small_card_takes_the_lightest_tier():
    result = suggest(make_config(), make_machine(vram=6.0))
    assert result["translation"] == "light"
    assert result["glossary"] == "light"


def test_suggest_on_a_tiny_card_warns_about_cpu_offload():
    """Карта есть, но влезать нечему: лёгкая ступень предлагается честно — с выгрузкой."""
    result = suggest(make_config(), make_machine(vram=2.0))
    assert result["translation"] == "light"
    assert any("не влезает ни один профиль" in item and "CPU" in item for item in result["warnings"])


def test_suggest_without_a_gpu_falls_back_to_the_lightest_tier():
    result = suggest(make_config(), make_machine(vram=0))
    assert result["translation"] == "light"
    assert any("GPU не найден" in item and "light" in item for item in result["warnings"])


def test_suggest_warns_about_ram_and_disk():
    result = suggest(make_config(), make_machine(vram=24.0, ram=8.0, disk=5.0))
    assert any("RAM 8 ГиБ" in item for item in result["warnings"])
    assert any("свободного диска 5 ГиБ" in item for item in result["warnings"])


# --- каталог закачки ---------------------------------------------------------


def test_bare_collect_takes_only_the_working_profiles():
    items = collect(make_config(), variant="cpu")
    assert {item.name for item in items} == {"big", "llama-server"}


def test_every_collect_shows_the_whole_registry():
    items = collect(make_config(), variant="cpu", every=True)
    assert {item.name for item in items} == {"big", "mid", "light", "llama-server"}


# --- команда doctor ----------------------------------------------------------


def test_doctor_offers_the_weights_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(system, "read_machine", lambda: make_machine(vram=24.0))
    code = main(["--config", registry(tmp_path, present=()), "doctor"])
    out = capsys.readouterr().out
    assert code == 0
    assert "RTX 3090" in out and "24.0 ГиБ" in out
    assert "big: влезает" in out and "mid: влезает" in out
    assert "Качать: translator weights big" in out


def test_doctor_suggests_a_lower_tier_for_a_weak_card(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(system, "read_machine", lambda: make_machine(vram=12.0))
    config = registry(tmp_path, present=(), llama=False)
    code = main(["--config", config, "doctor"])
    out = capsys.readouterr().out
    assert code == 0
    assert "big: не влезает" in out
    assert "model: mid" in out and "glossary_model: mid" in out
    assert "Качать: translator weights mid llama-server" in out


def test_doctor_says_nothing_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(system, "read_machine", lambda: make_machine(vram=24.0))
    config = registry(tmp_path, present=("big", "mid", "light"))
    assert main(["--config", config, "doctor"]) == 0
    assert "Всё нужное уже на диске" in capsys.readouterr().out


def write_doctor_config(tmp_path, profile: dict) -> str:
    path = tmp_path / "config.yaml"
    data = {
        "model": "big",
        "glossary_model": "big",
        "llama_bin": str(tmp_path / "bin" / "llama-server.exe"),
        "models": {"big": {"source": "repo/big", "ctx": 4096, "parallel": 3, **profile}},
    }
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return str(path)


def test_doctor_refuses_a_suggested_profile_without_a_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(system, "read_machine", lambda: make_machine(vram=24.0))
    config = write_doctor_config(tmp_path, {"vram": 23.1})
    assert main(["--config", config, "doctor"]) == 1
    err = capsys.readouterr().err
    assert "не задан file" in err
    assert "Всё нужное уже на диске" not in err
    assert "Качать" not in err, "профиль без file качать нечего — команда была бы ложной"


def test_doctor_refuses_a_missing_template(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(system, "read_machine", lambda: make_machine(vram=24.0))
    gguf = tmp_path / "models" / "big.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"GGUF" + bytes(2048))
    config = write_doctor_config(
        tmp_path, {"file": str(gguf), "template": str(tmp_path / "nope.jinja"), "vram": 23.1}
    )
    assert main(["--config", config, "doctor"]) == 1
    err = capsys.readouterr().err
    assert "шаблон не найден" in err
    assert "Всё нужное уже на диске" not in err


def test_doctor_names_the_lightest_tier_without_a_gpu(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(system, "read_machine", lambda: make_machine(vram=0))
    config = registry(tmp_path, present=())
    code = main(["--config", config, "doctor"])
    err = capsys.readouterr()
    assert code == 0
    assert "GPU не найден" in err.out
    assert "Качать: translator weights light" in err.out


def test_doctor_refuses_an_unreadable_config(tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text("model: [список\n", encoding="utf-8")
    assert main(["--config", str(path), "doctor"]) == 1
    assert "НЕ читается" in capsys.readouterr().err


def test_doctor_refuses_a_registry_without_the_vram_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(system, "read_machine", lambda: make_machine(vram=24.0))
    config = registry(tmp_path, present=("big",), blind=True)
    code = main(["--config", config, "doctor"])
    out = capsys.readouterr().out
    assert code == 1
    assert "VRAM не определён" in out
    assert "нет ключа vram" in out


# --- check и models больше не краснеют из-за запасных профилей ---------------


def test_check_ignores_a_spare_profile_without_its_file(tmp_path, capsys):
    config = registry(tmp_path, present=("big",))
    assert main(["--config", config, "check"]) == 0
    out = capsys.readouterr().out
    assert "mid — " in out and "не найден (не обязателен)" in out


def test_check_still_fails_on_the_working_profile(tmp_path, capsys):
    config = registry(tmp_path, present=(), llama=True)
    assert main(["--config", config, "check"]) == 1
    err = capsys.readouterr().err
    assert "models.big.file — нет файла" in err
    assert "Добрать недостающее: translator weights big" in err


def test_models_marks_the_working_profiles(tmp_path, capsys):
    config = registry(tmp_path, present=("big",))
    assert main(["--config", config, "models"]) == 0
    out = capsys.readouterr().out
    assert "big — big.gguf" in out
    assert "<- перевод, глоссарий" in out