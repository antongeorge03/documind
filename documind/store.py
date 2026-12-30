"""Documents in SQLite, search in FAISS.

SQLite is the source of truth and keeps every vector. A FAISS index per user is built from
it when first needed, so one user's search can never touch another user's documents, and
losing an index costs nothing.
"""

import sqlite3
import threading
from collections import defaultdict
from contextlib import contextmanager

import faiss
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta  (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, password TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), name TEXT NOT NULL,
    sha256 TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE (user_id, sha256));
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
"""


class Store:
    def __init__(self, path: str, embed_model: str):
        self.path = path
        self._indexes: dict[int, faiss.Index | None] = {}
        self._locks: dict[int, threading.Lock] = defaultdict(threading.Lock)
        with self.db() as c:
            c.execute("PRAGMA journal_mode = WAL")
            c.executescript(SCHEMA)
            c.execute("INSERT OR IGNORE INTO meta VALUES ('embed_model', ?)", (embed_model,))
            was = c.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()[0]
        if was != embed_model:  # vectors from different models cannot be compared
            raise SystemExit(f"{path} was built with EMBED_MODEL={was}. Use that, or a new DB_PATH.")

    @contextmanager
    def db(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            with c:
                yield c
        finally:
            c.close()

    def add_user(self, name: str, password: str) -> int | None:
        with self.db() as c:
            row = c.execute("INSERT OR IGNORE INTO users (name, password) VALUES (?, ?) RETURNING id",
                            (name, password)).fetchone()
        return row and row["id"]

    def user(self, name: str) -> sqlite3.Row | None:
        with self.db() as c:
            return c.execute("SELECT * FROM users WHERE name = ?", (name,)).fetchone()

    def has(self, user: int, sha256: str) -> bool:
        with self.db() as c:
            row = c.execute("SELECT 1 FROM documents WHERE user_id = ? AND sha256 = ?", (user, sha256)).fetchone()
        return row is not None

    def add_document(self, user: int, name: str, sha256: str, chunks: list[tuple[int, str]],
                     vectors: np.ndarray) -> int | None:
        """Returns None if this user already has the same file."""
        with self._locks[user]:
            with self.db() as c:
                row = c.execute("INSERT OR IGNORE INTO documents (user_id, name, sha256) VALUES (?, ?, ?) RETURNING id",
                                (user, name, sha256)).fetchone()
                if row is None:
                    return None
                c.executemany("INSERT INTO chunks (document_id, page, text, vector) VALUES (?, ?, ?, ?)",
                              [(row["id"], p, t, v.tobytes()) for (p, t), v in zip(chunks, vectors, strict=True)])
            self._indexes.pop(user, None)
        return row["id"]

    def documents(self, user: int) -> list[dict]:
        with self.db() as c:
            return [dict(r) for r in c.execute(
                """SELECT d.id, d.name, d.created_at, count(k.id) AS chunks FROM documents d
                   LEFT JOIN chunks k ON k.document_id = d.id WHERE d.user_id = ? GROUP BY d.id ORDER BY d.id DESC""",
                (user,))]

    def delete_document(self, user: int, document: int) -> bool:
        with self._locks[user]:
            with self.db() as c:
                gone = c.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (document, user)).rowcount
            self._indexes.pop(user, None)
        return gone > 0

    def _index(self, user: int) -> faiss.Index | None:
        with self._locks[user]:
            if user not in self._indexes:
                with self.db() as c:
                    rows = c.execute("""SELECT k.id, k.vector FROM chunks k JOIN documents d ON d.id = k.document_id
                                        WHERE d.user_id = ?""", (user,)).fetchall()
                index = None
                if rows:
                    vectors = np.frombuffer(b"".join(r["vector"] for r in rows), dtype="float32").reshape(len(rows), -1)
                    # Flat means exact: every vector is compared. It is fast enough far beyond 10,000 chunks.
                    index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
                    index.add_with_ids(vectors, np.array([r["id"] for r in rows], dtype="int64"))
                self._indexes[user] = index
            return self._indexes[user]

    def search(self, user: int, vector: np.ndarray, k: int) -> list[dict]:
        index = self._index(user)
        if index is None:
            return []
        scores, ids = index.search(vector.reshape(1, -1), k)
        best = {int(i): float(s) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0}
        with self.db() as c:
            # user_id is checked again here, so a mistake in the index could not leak a document.
            rows = c.execute(f"""SELECT k.id, k.page, k.text, d.id AS document_id, d.name AS document FROM chunks k
                                 JOIN documents d ON d.id = k.document_id
                                 WHERE d.user_id = ? AND k.id IN ({",".join("?" * len(best))})""",
                             (user, *best)).fetchall()
        return sorted(({**dict(r), "score": round(best[r["id"]], 4)} for r in rows), key=lambda h: -h["score"])
