from __future__ import annotations

import hashlib
from pathlib import Path
import sqlite3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS segments (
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


class TranslationMemory:
    def __init__(self, path: str | Path, model: str = "unknown") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    @staticmethod
    def hash_text(text: str) -> str:
        normalized = " ".join(text.split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def get(self, source: str, src_lang: str, tgt_lang: str) -> str | None:
        cursor = self.conn.execute(
            "SELECT target FROM segments WHERE src_hash=? AND src_lang=? AND tgt_lang=?",
            (self.hash_text(source), src_lang, tgt_lang),
        )
        row = cursor.fetchone()
        return row[0] if row else None

    def put(
        self,
        source: str,
        target: str,
        src_lang: str,
        tgt_lang: str,
        model: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO segments (src_hash, src_lang, tgt_lang, model, source, target)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (src_hash, src_lang, tgt_lang)
            DO UPDATE SET target = excluded.target,
                          model = excluded.model,
                          created_at = datetime('now')
            """,
            (self.hash_text(source), src_lang, tgt_lang, model or self.model, source, target),
        )

    def delete(self, source: str, src_lang: str, tgt_lang: str) -> int:
        cursor = self.conn.execute(
            "DELETE FROM segments WHERE src_hash=? AND src_lang=? AND tgt_lang=?",
            (self.hash_text(source), src_lang, tgt_lang),
        )
        return int(cursor.rowcount)

    def commit(self) -> None:
        self.conn.commit()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0])

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "TranslationMemory":
        return self

    def __exit__(self, *exc_info) -> None:
        self.commit()
        self.close()
