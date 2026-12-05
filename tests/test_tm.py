from __future__ import annotations

from translator.tm.store import TranslationMemory


def test_put_and_get(tmp_path):
    tm = TranslationMemory(tmp_path / "tm.sqlite3", model="test")
    tm.put("Hello world.", "Привет, мир.", "en", "ru")
    assert tm.get("Hello world.", "en", "ru") == "Привет, мир."
    assert tm.get("Hello   world.", "en", "ru") == "Привет, мир."
    assert tm.get("Hello world.", "en", "de") is None
    assert tm.count() == 1
    tm.close()


def test_upsert_updates_existing(tmp_path):
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    tm.put("Hello.", "Привет.", "en", "ru")
    tm.put("Hello.", "Здравствуйте.", "en", "ru")
    assert tm.count() == 1
    assert tm.get("Hello.", "en", "ru") == "Здравствуйте."
    tm.close()


def test_existing_hashes_batches_lookup(tmp_path):
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    tm.put("Hello.", "Привет.", "en", "ru")
    tm.put("Bye.", "Пока.", "en", "ru")
    tm.put("Hello.", "Hallo.", "en", "de")
    hashes = [TranslationMemory.hash_text("Hello."), TranslationMemory.hash_text("Bye.")]
    hashes.append(TranslationMemory.hash_text("Missing."))
    assert tm.existing_hashes(hashes, "en", "ru") == set(hashes[:2])
    assert tm.existing_hashes(hashes, "en", "de") == {hashes[0]}
    assert tm.existing_hashes([], "en", "ru") == set()
    tm.close()


def test_delete_removes_only_requested_pair(tmp_path):
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    tm.put("Hello.", "Привет.", "en", "ru")
    tm.put("Hello.", "Hallo.", "en", "de")
    assert tm.delete("Hello.", "en", "ru") == 1
    assert tm.get("Hello.", "en", "ru") is None
    assert tm.get("Hello.", "en", "de") == "Hallo."
    assert tm.delete("Hello.", "en", "ru") == 0
    tm.close()
