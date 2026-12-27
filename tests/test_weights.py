"""Загрузка весов: каталог из конфига, один поток, добор из `.part`, правка конфига.

Программа качает только то, на что ссылается конфиг: GGUF профилей (`file`, `draft`)
и бинарник llama-server. Тесты ходят в локальный stub-сервер с поддержкой Range —
наружу ни одного запроса, в CI сеть не нужна.
"""

from __future__ import annotations

import hashlib
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

import translator.cli as cli
import translator.weights as weights
from translator.cli import main
from translator.config import Config
from translator.llm.server import LiveServer
from translator.weights import (
    BIN_DIR,
    WeightItem,
    WeightsError,
    _head_size,
    collect,
    download,
    llama_asset,
    llama_variant,
    rewrite_config,
    unpack_binary,
)

PAYLOAD = b"GGUF" + bytes(range(256)) * 4095  # начинается с magic GGUF, ~1 МиБ
EXE = b"MZ" + bytes(2048)  # начинается с MZ: сойдёт за Windows-бинарник


class Stub:
    """Локальный HTTP-сервер: отдаёт один файл, умеет Range и может врать о размере."""

    def __init__(
        self,
        payload: bytes = PAYLOAD,
        *,
        ignore_range=False,
        declared=None,
        linked=None,
        etag=None,
        if_range=True,
        range_status=None,
        lie_range=False,
    ):
        self.payload = payload
        self.ignore_range = ignore_range
        self.declared = len(payload) if declared is None else declared
        self.linked = linked
        self.etag = etag
        self.if_range = if_range  # чтить If-Range: не совпал — отдаём файл целиком
        self.range_status = range_status  # статус вместо 206 при Range (например 416)
        self.lie_range = lie_range  # Content-Range с неверным смещением
        self.requests: list[tuple[str, str | None]] = []
        self.statuses: list[int] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                """Тишина в выводе pytest."""

            def do_HEAD(self):
                self._answer(head=True)

            def do_GET(self):
                self._answer()

            def _answer(self, head=False):
                rng = self.headers.get("Range")
                stub.requests.append((self.command, rng))
                start = 0
                partial = False
                if rng and not stub.ignore_range:
                    if stub.range_status is not None:
                        stub.statuses.append(stub.range_status)
                        self.send_response(stub.range_status)
                        self.end_headers()
                        return
                    match = re.match(r"bytes=(\d+)-", rng)
                    start = int(match.group(1)) if match else 0
                    # Честный If-Range: версия не та — файл целиком, а не хвост.
                    mismatch = (
                        stub.if_range and stub.etag is not None
                        and self.headers.get("If-Range") != stub.etag
                    )
                    if mismatch:
                        start = 0
                body = stub.payload[start:]
                partial = bool(start)
                status = 206 if partial else 200
                stub.statuses.append(status)
                self.send_response(status)
                if partial:
                    span_start = 0 if stub.lie_range else start
                    span = f"bytes {span_start}-{len(stub.payload) - 1}/{len(stub.payload)}"
                    self.send_header("Content-Range", span)
                if stub.etag:
                    self.send_header("ETag", stub.etag)
                if head and stub.linked is not None:
                    self.send_header("X-Linked-Size", str(stub.linked))
                else:
                    self.send_header("Content-Length", str(stub.declared if head else len(body)))
                self.end_headers()
                if not head:
                    self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def root(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    @property
    def url(self) -> str:
        return f"{self.root}/big.gguf"


def make_config(tmp_path, **overrides) -> Config:
    """Конфиг с одним профилем и источником; файлы на диске отсутствуют."""
    data = {
        "llama_bin": str(tmp_path / "bin" / "llama-server.exe"),
        "llama_port": 9099,
        "model": "big",
        "glossary_model": "big",
        "models": {
            "big": {
                "file": str(tmp_path / "models" / "big.gguf"),
                "source": "repo/model-gguf",
                "ctx": 4096,
                "parallel": 1,
            }
        },
        "models_dir": str(tmp_path / "download"),
        "llama_release": "b12974",
        "tm_path": str(tmp_path / "tm.sqlite3"),
    }
    data.update(overrides)
    return Config(**data)


def stub_item(url: str, tmp_path, **kwargs) -> WeightItem:
    fields = {
        "name": "big",
        "kind": "gguf",
        "url": url,
        "source": "repo/model-gguf",
        "target": tmp_path / "download" / "big.gguf",
        "artifact": tmp_path / "download" / "big.gguf",
        "current": tmp_path / "models" / "big.gguf",
        "section": "big",
        "field": "file",
    }
    fields.update(kwargs)
    return WeightItem(**fields)


def cli_config(tmp_path, **overrides) -> str:
    """Тот же конфиг, но файлом на диске — таким его читает `main`."""
    data = {
        "llama_bin": str(tmp_path / "bin" / "llama-server.exe"),
        "llama_port": 9099,
        "model": "big",
        "glossary_model": "big",
        "models": {
            "big": {
                "file": str(tmp_path / "models" / "big.gguf"),
                "source": "repo/model-gguf",
                "ctx": 4096,
            }
        },
        "models_dir": str(tmp_path / "download"),
        "llama_release": "b12974",
        "tm_path": str(tmp_path / "tm.sqlite3"),
    }
    data.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return str(path)


# --- каталог -----------------------------------------------------------------


def test_collect_takes_urls_from_the_config_profiles(tmp_path):
    items = {item.name: item for item in collect(make_config(tmp_path), variant="cpu")}
    assert set(items) == {"big", "llama-server"}

    big = items["big"]
    assert big.kind == "gguf"
    assert big.url == "https://huggingface.co/repo/model-gguf/resolve/main/big.gguf"
    assert big.target == tmp_path / "download" / "repo_model-gguf" / "big.gguf"
    assert big.current == tmp_path / "models" / "big.gguf"
    assert (big.section, big.field) == ("big", "file")
    assert not big.exists

    binary = items["llama-server"]
    assert binary.kind == "binary"
    assert binary.target == BIN_DIR / "llama-server.exe"
    assert binary.artifact.parent == tmp_path / "download"
    assert binary.artifact.name == "llama-b12974-bin-win-cpu-x64.zip"
    assert binary.section is None and binary.field == "llama_bin"


def test_collect_skips_profiles_without_a_source(tmp_path):
    cfg = make_config(tmp_path, models={"plain": {"file": str(tmp_path / "a.gguf")}})
    items = collect(cfg)
    assert [item.name for item in items] == ["llama-server"]


def test_collect_names_narrow_the_list(tmp_path):
    cfg = make_config(tmp_path)
    assert [item.name for item in collect(cfg, names=["big"])] == ["big"]
    assert [item.name for item in collect(cfg, names=["llama-server"])] == ["llama-server"]


def test_collect_rejects_an_unknown_explicit_name(tmp_path):
    """Опечатка в имени не растворяется в пустом списке: ошибка называет доступные."""
    with pytest.raises(WeightsError, match=r"Неизвестное имя: nope\. Доступны: big, llama-server"):
        collect(make_config(tmp_path), names=["nope"])


def test_collect_rejects_a_profile_without_a_source(tmp_path):
    cfg = make_config(tmp_path, models={"big": {"file": str(tmp_path / "models" / "big.gguf"), "ctx": 4096}})
    with pytest.raises(WeightsError, match=r"models\.big\.source"):
        collect(cfg, names=["big"])


def test_collect_rejects_a_profile_without_a_file(tmp_path):
    cfg = make_config(tmp_path, models={"big": {"source": "repo/model-gguf", "ctx": 4096}})
    with pytest.raises(WeightsError, match=r"models\.big\.file"):
        collect(cfg, names=["big"])


def test_collect_rejects_a_draft_without_a_draft_source(tmp_path):
    cfg = make_config(
        tmp_path,
        models={
            "big": {
                "file": str(tmp_path / "models" / "big.gguf"),
                "source": "repo/model-gguf",
                "draft": str(tmp_path / "models" / "draft.gguf"),
                "ctx": 4096,
            }
        },
    )
    with pytest.raises(WeightsError, match=r"models\.big\.draft_source"):
        collect(cfg, names=["big"])


def test_collect_dir_override_moves_the_download_folder(tmp_path):
    items = collect(make_config(tmp_path), dir_override=str(tmp_path / "other"))
    assert items[0].target == tmp_path / "other" / "repo_model-gguf" / "big.gguf"
    assert items[0].current == tmp_path / "models" / "big.gguf"


def test_collect_targets_of_different_sources_never_share_a_basename(tmp_path):
    """Одинаковые имена файлов из разных репозиториев не перезаписывают друг друга."""
    cfg = make_config(
        tmp_path,
        models={
            "one": {
                "file": str(tmp_path / "models" / "model.gguf"),
                "source": "first/repo",
                "ctx": 4096,
                "parallel": 1,
            },
            "two": {
                "file": str(tmp_path / "models" / "model.gguf"),
                "source": "second/repo",
                "ctx": 4096,
                "parallel": 1,
            },
        },
    )
    items = {item.name: item for item in collect(cfg, names=["one", "two"], variant="cpu")}
    assert items["one"].target != items["two"].target
    assert items["one"].target.parent != items["two"].target.parent
    assert items["one"].url != items["two"].url


def test_llama_asset_pins_the_release_and_rejects_the_rest():
    asset, url = llama_asset("b12974", "cuda-12.4")
    assert asset == "llama-b12974-bin-win-cuda-12.4-x64.zip"
    assert url == (
        "https://github.com/ggml-org/llama.cpp/releases/download/"
        "b12974/llama-b12974-bin-win-cuda-12.4-x64.zip"
    )
    with pytest.raises(WeightsError, match="Неизвестный вариант"):
        llama_asset("b12974", "rocm")


def test_llama_variant_falls_back_to_cpu(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("nvidia-smi нет")

    monkeypatch.setattr(weights.subprocess, "run", boom)
    assert llama_variant() == "cpu"

    class Done:
        returncode = 0
        stdout = "GPU 0: NVIDIA GeForce RTX 3090\n"

    monkeypatch.setattr(weights.subprocess, "run", lambda *a, **k: Done())
    assert llama_variant() == "cuda-12.4"


# --- загрузка ----------------------------------------------------------------


def test_download_writes_the_file_in_one_stream(tmp_path):
    with Stub() as stub:
        item = stub_item(stub.url, tmp_path)
        landed = download(item, quiet=True)
        assert landed.read_bytes() == PAYLOAD
        gets = [entry for entry in stub.requests if entry[0] == "GET"]
        assert len(gets) == 1
        assert gets[0][1] is None  # первый запрос без Range: поток один


def test_download_resumes_from_the_part_file(tmp_path):
    with Stub() as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD[:4096])
        download(item, quiet=True)
        assert item.artifact.read_bytes() == PAYLOAD
        assert ("GET", "bytes=4096-") in stub.requests
        assert not part.exists()


def test_download_resume_confirms_the_version_with_if_range(tmp_path):
    quoted = f'"{hashlib.sha256(PAYLOAD).hexdigest()}"'
    with Stub(etag=quoted) as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD[:4096])
        Path(str(part) + ".etag").write_text(quoted, encoding="utf-8")
        download(item, quiet=True)
        assert item.artifact.read_bytes() == PAYLOAD
        assert ("GET", "bytes=4096-") in stub.requests
        assert 206 in stub.statuses, "добор продолжен, а не начат заново"


def test_download_starts_over_when_the_resume_version_changed(tmp_path):
    """If-Range не совпал: сервер отдал файл целиком, склейки двух версий нет."""
    stale = '"' + "a" * 64 + '"'
    with Stub(etag=f'"{hashlib.sha256(PAYLOAD).hexdigest()}"') as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD[:4096])
        Path(str(part) + ".etag").write_text(stale, encoding="utf-8")
        download(item, quiet=True)
        assert item.artifact.read_bytes() == PAYLOAD
        assert ("GET", "bytes=4096-") in stub.requests
        assert 200 in stub.statuses and 206 not in stub.statuses


def test_download_starts_over_when_the_server_confirms_a_foreign_range(tmp_path):
    """Сервер игнорирует If-Range, но ETag выдаёт смену версии: 206 не принимается."""
    stale = '"' + "b" * 64 + '"'
    with Stub(etag=f'"{hashlib.sha256(PAYLOAD).hexdigest()}"', if_range=False) as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD[:4096])
        Path(str(part) + ".etag").write_text(stale, encoding="utf-8")
        download(item, quiet=True)
        assert item.artifact.read_bytes() == PAYLOAD
        gets = [entry for entry in stub.requests if entry[0] == "GET"]
        assert gets[0][1] == "bytes=4096-" and gets[1][1] is None


def test_download_does_not_trust_a_wrong_content_range(tmp_path):
    with Stub(lie_range=True) as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD[:4096])
        download(item, quiet=True)
        assert item.artifact.read_bytes() == PAYLOAD
        gets = [entry for entry in stub.requests if entry[0] == "GET"]
        assert gets[0][1] == "bytes=4096-" and gets[1][1] is None


def test_download_publishes_a_verified_full_part_without_redownloading(tmp_path):
    """Долитый .part публикуется по sha256 из ETag — без doomed Range и без 416."""
    quoted = f'"{hashlib.sha256(PAYLOAD).hexdigest()}"'
    with Stub(etag=quoted) as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD)
        Path(str(part) + ".etag").write_text(quoted, encoding="utf-8")
        landed = download(item, quiet=True)
        assert landed.read_bytes() == PAYLOAD
        assert [entry for entry in stub.requests if entry[0] == "GET"] == []
        assert not part.exists()


def test_download_starts_over_when_a_full_part_cannot_be_verified(tmp_path):
    """Полный .part без проверяемого хеша не публикуется вслепую — закачка с нуля."""
    with Stub() as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD)
        download(item, quiet=True)
        assert item.artifact.read_bytes() == PAYLOAD
        gets = [entry for entry in stub.requests if entry[0] == "GET"]
        assert len(gets) == 1 and gets[0][1] is None


def test_download_starts_over_when_a_full_part_has_the_wrong_hash(tmp_path):
    quoted = f'"{hashlib.sha256(PAYLOAD).hexdigest()}"'
    with Stub(etag=quoted) as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD[::-1])  # тот же размер, другие байты
        Path(str(part) + ".etag").write_text(quoted, encoding="utf-8")
        download(item, quiet=True)
        assert item.artifact.read_bytes() == PAYLOAD
        gets = [entry for entry in stub.requests if entry[0] == "GET"]
        assert len(gets) == 1 and gets[0][1] is None


def test_download_rejects_bytes_that_break_the_promised_hash(tmp_path):
    quoted = f'"{hashlib.sha256(PAYLOAD).hexdigest()}"'
    with Stub(payload=PAYLOAD[::-1], etag=quoted) as stub:
        item = stub_item(stub.url, tmp_path)
        with pytest.raises(WeightsError, match="sha256"):
            download(item, quiet=True)
        assert not item.artifact.exists()
        assert not Path(str(item.artifact) + ".part").exists()
        assert not Path(str(item.artifact) + ".part.etag").exists()


def test_download_recovers_from_416_on_a_valid_range(tmp_path):
    with Stub(range_status=416) as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD[:4096])
        download(item, quiet=True)
        assert item.artifact.read_bytes() == PAYLOAD
        gets = [entry for entry in stub.requests if entry[0] == "GET"]
        assert gets[0][1] == "bytes=4096-" and gets[1][1] is None


def test_download_restarts_when_the_server_ignores_range(tmp_path):
    with Stub(ignore_range=True) as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(PAYLOAD[:4096])
        download(item, quiet=True)
        # Иначе добор дописал бы середину файла к первым 4 КиБ и файл бы рассохся.
        assert item.artifact.read_bytes() == PAYLOAD


def test_download_keeps_the_part_file_when_the_size_does_not_match(tmp_path):
    with Stub(declared=len(PAYLOAD) + 16) as stub:
        item = stub_item(stub.url, tmp_path)
        with pytest.raises(WeightsError, match="вместо обещанных"):
            download(item, quiet=True)
        part = Path(str(item.artifact) + ".part")
        assert part.stat().st_size == len(PAYLOAD)
        assert not item.artifact.exists()


def test_download_drops_a_part_file_longer_than_the_original(tmp_path):
    with Stub(payload=PAYLOAD[:1024]) as stub:
        item = stub_item(stub.url, tmp_path)
        part = Path(str(item.artifact) + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(b"x" * 4096)
        download(item, quiet=True)
        assert item.artifact.read_bytes() == PAYLOAD[:1024]


def test_download_logs_the_sha256_and_the_url(tmp_path):
    log = tmp_path / "weights.log"
    with Stub() as stub:
        download(stub_item(stub.url, tmp_path), log_path=log, quiet=True)
    text = log.read_text(encoding="utf-8")
    assert stub.url in text
    assert hashlib.sha256(PAYLOAD).hexdigest() in text


def test_head_size_prefers_the_linked_header():
    with Stub(linked=len(PAYLOAD), declared=999) as stub:
        assert _head_size(stub.url) == len(PAYLOAD)
    with Stub() as stub:
        assert _head_size(stub.url) == len(PAYLOAD)


def test_download_reports_a_dead_server(tmp_path):
    item = stub_item("http://127.0.0.1:1/big.gguf", tmp_path)
    with pytest.raises(WeightsError, match="сеть недоступна"):
        download(item, quiet=True)


# --- распаковка бинарника ----------------------------------------------------


def make_archive(tmp_path, members: dict[str, str | bytes]) -> Path:
    archive = tmp_path / "llama-b12974-bin-win-cpu-x64.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, body in members.items():
            bundle.writestr(name, body)
    return archive


def binary_item(archive: Path, tmp_path) -> WeightItem:
    return WeightItem(
        name="llama-server",
        kind="binary",
        url="https://example.invalid/llama.zip",
        source="llama-b12974-bin-win-cpu-x64.zip",
        target=tmp_path / "bin" / "llama-server.exe",
        artifact=archive,
        current=None,
        section=None,
        field="llama_bin",
    )


def test_unpack_binary_strips_the_release_folder(tmp_path):
    folder = "llama-b12974-bin-win-cpu-x64/"
    archive = make_archive(
        tmp_path,
        {
            folder + "llama-server.exe": b"MZ",
            folder + "llama-server.exe.manifest": b"xml",
            folder + "ggml/llama.dll": b"dll",
        },
    )
    landed = unpack_binary(binary_item(archive, tmp_path))
    assert landed.read_bytes() == b"MZ"
    assert (tmp_path / "bin" / "llama-server.exe.manifest").read_bytes() == b"xml"
    assert (tmp_path / "bin" / "ggml" / "llama.dll").read_bytes() == b"dll"
    assert not archive.exists()


def test_unpack_binary_searches_when_the_exe_is_deeper(tmp_path):
    archive = make_archive(
        tmp_path,
        {"build/bin/Release/llama-server.exe": b"MZ", "build/bin/Release/curl.dll": b"dll"},
    )
    landed = unpack_binary(binary_item(archive, tmp_path))
    assert landed.read_bytes() == b"MZ"
    assert (tmp_path / "bin" / "curl.dll").read_bytes() == b"dll"


def test_unpack_binary_rejects_an_archive_without_the_exe(tmp_path):
    archive = make_archive(tmp_path, {"llama-b12974/README.md": b"readme"})
    with pytest.raises(WeightsError, match="нет llama-server.exe"):
        unpack_binary(binary_item(archive, tmp_path))


def test_unpack_binary_rolls_back_a_failed_install(tmp_path, monkeypatch):
    """Сбой на занятом файле возвращает bin/ целиком к прежнему виду.

    Смешанный пакет (новый exe со старыми DLL) был бы пропущен повторным
    прогоном: exe уже есть, а сервер на нём не поднимется.
    """
    folder = "llama-b12974-bin-win-cpu-x64/"
    archive = make_archive(
        tmp_path,
        {folder + "llama-server.exe": b"MZ", folder + "ggml/llama.dll": b"dll"},
    )
    bin_dir = tmp_path / "bin"
    (bin_dir / "ggml").mkdir(parents=True)
    (bin_dir / "llama-server.exe").write_bytes(b"OLD")
    (bin_dir / "ggml" / "llama.dll").write_bytes(b"OLD")

    real_replace = weights.os.replace

    def replace(src, dst, **kwargs):
        if ".install-" in str(src) and str(dst).endswith("llama-server.exe"):
            raise OSError("файл занят другим процессом")
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(weights.os, "replace", replace)
    with pytest.raises(WeightsError, match="пакет не заменён"):
        unpack_binary(binary_item(archive, tmp_path))
    assert (bin_dir / "llama-server.exe").read_bytes() == b"OLD"
    assert (bin_dir / "ggml" / "llama.dll").read_bytes() == b"OLD"
    assert archive.exists(), "архив живёт до успешной установки"
    assert not list(bin_dir.glob(".install-*"))
    assert not list(bin_dir.glob(".backup-*"))


def test_unpack_binary_keeps_the_zip_until_the_install_succeeds(tmp_path):
    folder = "llama-b12974-bin-win-cpu-x64/"
    archive = make_archive(tmp_path, {folder + "llama-server.exe": b"MZ"})
    unpack_binary(binary_item(archive, tmp_path))
    assert not archive.exists()


# --- правка конфига ----------------------------------------------------------

CONFIG_TEXT = """llama_bin: F:/llama/bin/llama-server.exe

models:
  big:
    # GGUF основной модели
    file: F:/llama/models/big/big.gguf
    draft: F:/llama/models/small/small.gguf
    ctx: 4096
  small:
    file: F:/llama/models/small/small.gguf
"""


def write_config(tmp_path, text=CONFIG_TEXT, name="config.yaml") -> Path:
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return path


def test_rewrite_config_replaces_one_line_and_keeps_the_rest(tmp_path):
    path = write_config(tmp_path)
    item = stub_item("https://example.invalid/big.gguf", tmp_path)
    item.current = Path("F:/нет/big.gguf")
    changed = rewrite_config(path, item)
    assert changed is not None and changed.startswith("file: ")
    assert changed.endswith("big.gguf")

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[4] == "    # GGUF основной модели"
    assert lines[5] == "    " + changed
    assert lines[6] == "    draft: F:/llama/models/small/small.gguf"
    assert lines[7] == "    ctx: 4096"
    assert lines[8] == "  small:"
    assert lines[9] == "    file: F:/llama/models/small/small.gguf"
    assert "F:/llama/models/big" not in "\n".join(lines)


def test_rewrite_config_scopes_the_section_to_one_profile(tmp_path):
    path = write_config(tmp_path)
    item = stub_item("https://example.invalid/small.gguf", tmp_path, section="small")
    item.current = Path("F:/нет/small.gguf")
    item.target = tmp_path / "download" / "small.gguf"
    changed = rewrite_config(path, item)
    lines = path.read_text(encoding="utf-8").splitlines()
    # Тот же ключ `file` встречается в двух профилях: правка обязана достать второй.
    assert lines[5] == "    file: F:/llama/models/big/big.gguf"
    assert lines[9].startswith("    file: ")
    assert lines[9].endswith("download/small.gguf")
    assert changed.endswith("small.gguf")


def test_rewrite_config_leaves_a_machine_with_weights_alone(tmp_path):
    (tmp_path / "models").mkdir()
    path = write_config(tmp_path)
    present = tmp_path / "models" / "big.gguf"
    present.write_bytes(b"gguf")
    item = stub_item("https://example.invalid/big.gguf", tmp_path, current=present)
    assert rewrite_config(path, item) is None
    assert path.read_text(encoding="utf-8") == CONFIG_TEXT


def test_rewrite_config_rewrites_the_binary_path(tmp_path):
    path = write_config(tmp_path)
    item = WeightItem(
        name="llama-server",
        kind="binary",
        url="https://example.invalid/llama.zip",
        source="asset.zip",
        target=tmp_path / "bin" / "llama-server.exe",
        artifact=tmp_path / "asset.zip",
        current=Path("F:/нет/llama-server.exe"),
        section=None,
        field="llama_bin",
    )
    changed = rewrite_config(path, item)
    assert changed == "llama_bin: " + item.target.as_posix()
    first = path.read_text(encoding="utf-8").splitlines()[0]
    assert first == changed
    assert "F:/llama/bin" not in path.read_text(encoding="utf-8")


def test_rewrite_config_keeps_crlf_endings(tmp_path):
    path = write_config(tmp_path, CONFIG_TEXT.replace("\n", "\r\n"))
    item = stub_item("https://example.invalid/big.gguf", tmp_path)
    item.current = Path("F:/нет/big.gguf")
    rewrite_config(path, item)
    raw = path.read_bytes()
    assert raw.count(b"\r\n") == CONFIG_TEXT.count("\n")
    assert raw.count(b"\n") == raw.count(b"\r\n")
    assert b"download" in raw


def test_rewrite_config_keeps_the_inline_comment(tmp_path):
    """Inline-комментарий переписываемой строки не выбрасывается.

    Раньше строка собиралась заново без хвоста: `file: путь  # основная`
    терял своё пояснение, хотя отдельно стоящие комментарии переживались.
    """
    text = CONFIG_TEXT.replace(
        "    file: F:/llama/models/big/big.gguf",
        '    file: "F:/llama/models/big/big.gguf"  # основная модель',
    )
    path = write_config(tmp_path, text)
    item = stub_item("https://example.invalid/big.gguf", tmp_path)
    item.current = Path("F:/нет/big.gguf")
    rewrite_config(path, item)
    line = path.read_text(encoding="utf-8").splitlines()[5]
    assert line.endswith("# основная модель")
    assert "download" in line


def test_rewrite_config_failure_leaves_the_config_untouched(tmp_path, monkeypatch):
    """Сбой записи не оставляет усечённый конфиг и мусора рядом с ним.

    Запись шла в сам конфиг: обрыв посреди write_text терял файл целиком.
    Теперь оригинал подменяется готовым временным файлом одним os.replace.
    """
    crlf = CONFIG_TEXT.replace("\n", "\r\n")
    path = write_config(tmp_path, crlf)
    item = stub_item("https://example.invalid/big.gguf", tmp_path)
    item.current = Path("F:/нет/big.gguf")

    def boom(*args, **kwargs):
        raise OSError("диск переполнен")

    monkeypatch.setattr(weights.os, "replace", boom)
    with pytest.raises(OSError, match="диск переполнен"):
        rewrite_config(path, item)
    assert path.read_bytes() == crlf.encode("utf-8")
    assert not list(tmp_path.glob("*.weights.tmp"))


def test_yaml_scalar_quotes_only_when_needed():
    assert weights._yaml_scalar("data/models/repo_x/big.gguf") == "data/models/repo_x/big.gguf"
    assert weights._yaml_scalar("F:/llama/models/big.gguf") == "F:/llama/models/big.gguf"
    assert weights._yaml_scalar("C:/#1/big.gguf") == "'C:/#1/big.gguf'"
    assert weights._yaml_scalar("weird: name") == "'weird: name'"


def test_rewrite_config_fails_when_the_key_is_absent(tmp_path):
    path = write_config(tmp_path)
    item = stub_item("https://example.invalid/big.gguf", tmp_path, field="template")
    item.current = Path("F:/нет/template")
    with pytest.raises(WeightsError, match="не нашлась строка"):
        rewrite_config(path, item)


# --- команда -----------------------------------------------------------------


def test_weights_list_needs_no_network(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    code = main(["--config", cli_config(tmp_path), "weights", "--list"])
    out = capsys.readouterr().out
    assert code == 0
    assert f"Папка выгрузки: {tmp_path / 'download'}" in out
    assert "https://huggingface.co/repo/model-gguf/resolve/main/big.gguf" in out
    assert "нет: " in out
    assert not (tmp_path / "download").exists()


def test_weights_skips_files_that_are_already_there(tmp_path, monkeypatch, capsys):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(PAYLOAD)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server.exe").write_bytes(EXE)
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    monkeypatch.setattr(cli, "reports_dir", lambda: tmp_path)
    asked: list[str] = []
    monkeypatch.setattr(
        weights, "download", lambda item, **kwargs: asked.append(item.name) or item.target
    )
    code = main(["--config", cli_config(tmp_path), "weights"])
    assert code == 0
    assert asked == []
    assert "уже есть" in capsys.readouterr().out


def test_weights_names_an_unknown_profile(tmp_path, monkeypatch, capsys):
    code = main(["--config", cli_config(tmp_path), "weights", "nope"])
    assert code == 1
    assert "Доступны: big, llama-server" in capsys.readouterr().err


def test_weights_downloads_a_missing_gguf_and_fixes_the_config(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    monkeypatch.setattr(cli, "reports_dir", lambda: tmp_path)
    config = cli_config(tmp_path)
    with Stub() as stub:
        monkeypatch.setattr(weights, "HF_RESOLVE", stub.root + "/{name}")
        assert main(["--config", config, "weights", "big"]) == 0
        out = capsys.readouterr().out
        assert "готов" in out
        assert (tmp_path / "download" / "repo_model-gguf" / "big.gguf").read_bytes() == PAYLOAD
        # Конфиг теперь указывает на скачанный файл: повторный запуск ничего не качает.
        assert "big.gguf" in Path(config).read_text(encoding="utf-8")
        before = len(stub.requests)
        assert main(["--config", config, "weights", "big"]) == 0
        assert len(stub.requests) == before


def test_check_points_at_the_weights_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server.exe").write_bytes(EXE)
    config = cli_config(tmp_path)
    code = main(["--config", config, "check"])
    err = capsys.readouterr().err
    assert code == 1
    assert "Добрать недостающее: translator weights big" in err


def test_check_stays_quiet_when_everything_is_there(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(PAYLOAD)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server.exe").write_bytes(EXE)
    config = cli_config(tmp_path)
    assert main(["--config", config, "check"]) == 0
    assert "Добрать недостающее" not in capsys.readouterr().err


def test_weights_redownloads_a_file_that_lost_its_magic(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    monkeypatch.setattr(cli, "reports_dir", lambda: tmp_path)
    config = cli_config(tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(b"truncated junk, no magic")
    asked: list[str] = []
    monkeypatch.setattr(
        weights, "download", lambda item, **kwargs: asked.append(item.name) or item.target
    )
    assert main(["--config", config, "weights", "big"]) == 0
    assert asked == ["big"], "файл без GGUF-заголовка обязан перекачаться"
    assert "готов" in capsys.readouterr().out


def test_check_flags_a_gguf_that_lost_its_magic(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(b"junk")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server.exe").write_bytes(EXE)
    config = cli_config(tmp_path)
    assert main(["--config", config, "check"]) == 1
    err = capsys.readouterr().err
    assert "заголовка GGUF" in err
    assert "Добрать недостающее: translator weights big" in err


def test_check_flags_a_binary_that_lost_its_magic(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(PAYLOAD)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server.exe").write_bytes(b"junk")
    config = cli_config(tmp_path)
    assert main(["--config", config, "check"]) == 1
    assert "не похож на exe" in capsys.readouterr().err


def test_check_flags_a_foreign_server_on_the_port(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(PAYLOAD)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server.exe").write_bytes(EXE)
    monkeypatch.setattr(
        cli, "_live_server", lambda cfg: {"state": "ok", "alias": "other", "file": ""}
    )
    config = cli_config(tmp_path)
    assert main(["--config", config, "check"]) == 1
    err = capsys.readouterr().err
    assert "чужой llama-server (other)" in err
    assert "llama_port" in err


def test_check_notes_a_server_holding_the_right_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(PAYLOAD)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server.exe").write_bytes(EXE)
    monkeypatch.setattr(
        cli, "_live_server", lambda cfg: {"state": "ok", "alias": "big", "file": ""}
    )
    config = cli_config(tmp_path)
    assert main(["--config", config, "check"]) == 0
    assert "Порт занят сервером с нужной моделью" in capsys.readouterr().out


def _healthy_tree(tmp_path, monkeypatch):
    """Окружение без единой проблемы: остаётся подставить только живой порт."""
    monkeypatch.setattr(weights, "llama_variant", lambda: "cpu")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(PAYLOAD)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-server.exe").write_bytes(EXE)
    return cli_config(tmp_path)


def test_check_promises_adoption_only_when_the_rule_agrees(tmp_path, monkeypatch, capsys):
    """`check` и `ServerManager.ensure` обязаны применять одно правило.

    Обещание подхвата, которого при запуске не случится, хуже честной ошибки:
    человек положится на тёплый сервер и получит отказ в середине книги.
    """
    config = _healthy_tree(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli,
        "_live_server",
        lambda cfg: {
            "state": "ok",
            "alias": "big",
            "file": str(tmp_path / "models" / "big.gguf"),
            "server": LiveServer(
                alias="big",
                file=str(tmp_path / "models" / "big.gguf"),
                slots=5,
                ctx=8192,
                template="",
                build="b12974-72a780e6a",
            ),
        },
    )

    assert main(["--config", config, "check"]) == 0

    out = capsys.readouterr().out
    assert "не перезапуская" in out and "студия и дочерние задачи" in out


def test_check_flags_a_matching_model_too_small_for_the_profile(tmp_path, monkeypatch, capsys):
    config = _healthy_tree(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli,
        "_live_server",
        lambda cfg: {
            "state": "ok",
            "alias": "big",
            "file": str(tmp_path / "models" / "big.gguf"),
            "server": LiveServer(
                alias="big",
                file=str(tmp_path / "models" / "big.gguf"),
                slots=1,
                ctx=4096,
                template="",
                build="b12974-72a780e6a",
            ),
        },
    )

    assert main(["--config", config, "check"]) == 1

    err = capsys.readouterr().err
    assert "сервер ей не годится" in err and "слотов 1" in err
    assert "llama_port —" in err and "llama-stop.cmd" in err


def test_check_waits_out_a_server_that_is_still_loading(tmp_path, monkeypatch, capsys):
    """Пока GGUF грузится, `/props` отвечает ошибкой — модель не опознана.

    Совет «остановите его» на собственном же догружающемся сервере и есть та
    вчерашняя блокировка: человек снимает тёплую модель, а следующая загрузка
    снова застанет порт в этом состоянии.
    """
    config = _healthy_tree(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli,
        "_live_server",
        lambda cfg: {"state": "loading", "alias": "", "file": "", "server": None},
    )

    assert main(["--config", config, "check"]) == 0

    out = capsys.readouterr().out
    assert "грузит модель" in out and "под тот же заработает на нём" in out


def test_check_still_problems_a_ready_server_it_cannot_identify(tmp_path, monkeypatch, capsys):
    """/health говорит «готов», /props — нет: это не загрузка, а неопознанный порт."""
    config = _healthy_tree(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli,
        "_live_server",
        lambda cfg: {"state": "ok", "alias": "", "file": "", "server": None},
    )

    assert main(["--config", config, "check"]) == 1

    err = capsys.readouterr().err
    assert "модель не опознана" in err and "llama_port" in err


def test_live_server_maps_the_props_of_a_running_process(tmp_path, monkeypatch):
    props = {
        "model_alias": "big",
        "model_path": "F:/llama/models/big.gguf",
        "total_slots": 5,
        "default_generation_settings": {"n_ctx": 8192},
        "build_info": "b12974-72a780e6a",
    }

    class FakeClient:
        def __init__(self, base_url: str, **kwargs):
            self.base_url = base_url

        def health(self) -> str:
            return "ok"

        def props(self) -> dict:
            return props

    monkeypatch.setattr(cli, "LlamaClient", FakeClient)

    live = cli._live_server(Config())

    assert live["state"] == "ok" and live["alias"] == "big"
    assert live["file"].endswith("big.gguf")
    assert (live["server"].slots, live["server"].ctx) == (5, 8192)


def test_live_server_of_a_loading_process_has_nothing_to_compare(tmp_path, monkeypatch):
    """Пока GGUF грузится, `/props` отвечает ошибкой: сервер есть, сверять нечего."""

    class FakeClient:
        def __init__(self, base_url: str, **kwargs):
            pass

        def health(self) -> str:
            return "loading"

        def props(self) -> dict:
            raise cli.LlamaError("503")

    monkeypatch.setattr(cli, "LlamaClient", FakeClient)

    live = cli._live_server(Config())

    assert live["state"] == "loading" and live["server"] is None