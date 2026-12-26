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
    degraded   INTEGER NOT NULL DEFAULT 0,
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
        # Базы прежних версий без колонки: признана запись неполной или нет —
        # неизвестно, поэтому старые строки остаются «не помеченными».
        columns = {row[1] for row in self.conn.execute("PRAGMA table_info(segments)")}
        if "degraded" not in columns:
            self.conn.execute(
                "ALTER TABLE segments ADD COLUMN degraded INTEGER NOT NULL DEFAULT 0"
            )
        self.conn.commit()

    @staticmethod
    def hash_text(text: str) -> str:
        normalized = " ".join(text.split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def get(self, source: str, src_lang: str, tgt_lang: str) -> str | None:
        row = self._row(source, src_lang, tgt_lang)
        return row[0] if row else None

    def get_row(
        self, source: str, src_lang: str, tgt_lang: str
    ) -> tuple[str, bool] | None:
        """Перевод и признак неполноты: разметка блока в этом ответе потеряна.

        Неполную запись нельзя выдавать за сертифицированную, но и заново
        спрашивать модель каждый прогон смысла нет — она уже ответила так.
        """
        row = self._row(source, src_lang, tgt_lang)
        return (row[0], bool(row[1])) if row else None

    def _row(self, source: str, src_lang: str, tgt_lang: str):
        cursor = self.conn.execute(
            "SELECT target, degraded FROM segments WHERE src_hash=? AND src_lang=? AND tgt_lang=?",
            (self.hash_text(source), src_lang, tgt_lang),
        )
        return cursor.fetchone()

    def existing_hashes(
        self, hashes: set[str] | list[str], src_lang: str, tgt_lang: str
    ) -> set[str]:
        """Какие из хэшей уже есть в TM: одна пачка запросов вместо N SELECT."""
        unique = list(dict.fromkeys(hashes))
        found: set[str] = set()
        for start in range(0, len(unique), 900):
            part = unique[start : start + 900]
            placeholders = ",".join("?" * len(part))
            cursor = self.conn.execute(
                "SELECT src_hash FROM segments "
                f"WHERE src_lang=? AND tgt_lang=? AND src_hash IN ({placeholders})",
                (src_lang, tgt_lang, *part),
            )
            found.update(row[0] for row in cursor)
        return found

    def put(
        self,
        source: str,
        target: str,
        src_lang: str,
        tgt_lang: str,
        model: str | None = None,
        degraded: bool = False,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO segments (src_hash, src_lang, tgt_lang, model, source, target, degraded)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (src_hash, src_lang, tgt_lang)
            DO UPDATE SET target = excluded.target,
                          model = excluded.model,
                          degraded = excluded.degraded,
                          created_at = datetime('now')
            """,
            (
                self.hash_text(source),
                src_lang,
                tgt_lang,
                model or self.model,
                source,
                target,
                int(degraded),
            ),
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
