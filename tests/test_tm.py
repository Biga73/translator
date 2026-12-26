from __future__ import annotations

import sqlite3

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


def test_degraded_flag_roundtrips(tmp_path):
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    tm.put("Hello.", "Привет.", "en", "ru", degraded=True)
    assert tm.get_row("Hello.", "en", "ru") == ("Привет.", True)
    assert tm.get("Hello.", "en", "ru") == "Привет."
    # Перезапись без флага снимает метку: перевод с полной разметкой.
    tm.put("Hello.", "⟦1⟧Привет⟦/1⟧.", "en", "ru")
    assert tm.get_row("Hello.", "en", "ru") == ("⟦1⟧Привет⟦/1⟧.", False)
    tm.close()


def test_legacy_database_gains_the_column(tmp_path):
    """База прежней версии: колонка добавляется при открытии, строки остаются.

    Признана ли запись неполной — по таким строкам неизвестно, поэтому они
    считаются обычными: первый прогон переспросит их один раз и поставит метку.
    """
    path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE segments (
            src_hash   TEXT NOT NULL,
            src_lang   TEXT NOT NULL,
            tgt_lang   TEXT NOT NULL,
            model      TEXT NOT NULL,
            source     TEXT NOT NULL,
            target     TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (src_hash, src_lang, tgt_lang)
        );
        """
    )
    conn.execute(
        "INSERT INTO segments (src_hash, src_lang, tgt_lang, model, source, target)"
        " VALUES (?, 'en', 'ru', 'old', 'Hello.', 'Привет.')",
        (TranslationMemory.hash_text("Hello."),),
    )
    conn.commit()
    conn.close()

    tm = TranslationMemory(path)
    assert tm.get_row("Hello.", "en", "ru") == ("Привет.", False)
    tm.put("Bye.", "Пока.", "en", "ru", degraded=True)
    assert tm.get_row("Bye.", "en", "ru") == ("Пока.", True)
    tm.close()
