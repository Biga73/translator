from __future__ import annotations

from translator.cli import main


def test_broken_epub_is_reported_without_traceback(tmp_path, capsys):
    broken = tmp_path / "broken.epub"
    broken.write_bytes(b"not a zip archive")

    code = main(["translate", str(broken), "--no-tm"])

    captured = capsys.readouterr()
    assert code == 1
    assert "Ошибка:" in captured.err
    assert "Traceback" not in captured.err
