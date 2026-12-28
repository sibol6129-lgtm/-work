"""SQLite-backed vector persistence with per-model isolation and transactional updates."""
from __future__ import annotations

import sqlite3
from pathlib import Path
import numpy as np


class VectorStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.path)
        self.con.execute("PRAGMA foreign_keys=ON")
        self.con.executescript("""
        CREATE TABLE IF NOT EXISTS files (
            id INTEGER PRIMARY KEY, kind TEXT NOT NULL, model TEXT NOT NULL,
            path TEXT NOT NULL, size INTEGER NOT NULL, mtime INTEGER NOT NULL,
            UNIQUE(kind, model, path)
        );
        CREATE TABLE IF NOT EXISTS vectors (
            file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL, page INTEGER, content TEXT,
            dim INTEGER NOT NULL, embedding BLOB NOT NULL,
            PRIMARY KEY(file_id, ordinal)
        );
        CREATE INDEX IF NOT EXISTS idx_files_kind_model ON files(kind, model);
        """)

    def close(self):
        self.con.close()

    def unchanged(self, kind, model, path):
        path = Path(path).resolve()
        st = path.stat()
        row = self.con.execute(
            "SELECT size, mtime FROM files WHERE kind=? AND model=? AND path=?",
            (kind, model, str(path))).fetchone()
        return row == (st.st_size, st.st_mtime_ns)

    def replace(self, kind, model, path, segments, embeddings):
        path = Path(path).resolve()
        st = path.stat()
        if len(segments) != len(embeddings) or not len(segments):
            raise ValueError("Segments and vectors must have same non-zero length.")
        with self.con:
            self.con.execute("DELETE FROM files WHERE kind=? AND model=? AND path=?",
                             (kind, model, str(path)))
            cur = self.con.execute(
                "INSERT INTO files(kind,model,path,size,mtime) VALUES(?,?,?,?,?)",
                (kind, model, str(path), st.st_size, st.st_mtime_ns))
            values = []
            for i, ((page, text), vector) in enumerate(zip(segments, embeddings)):
                vector = np.asarray(vector, dtype="<f4")
                if vector.ndim != 1 or not np.isfinite(vector).all():
                    raise ValueError("Invalid embedding")
                values.append((cur.lastrowid, i, page, text, vector.size, vector.tobytes()))
            self.con.executemany("INSERT INTO vectors VALUES(?,?,?,?,?,?)", values)

    def remove_path(self, path):
        with self.con:
            self.con.execute("DELETE FROM files WHERE path=?", (str(Path(path).resolve()),))

    def search(self, kind, model, query, top_k):
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        rows = self.con.execute("""
            SELECT f.path, v.page, v.content, v.dim, v.embedding
            FROM files f JOIN vectors v ON f.id=v.file_id
            WHERE f.kind=? AND f.model=? ORDER BY f.path,v.ordinal
            """, (kind, model))
        best = {}
        for path, page, content, dim, blob in rows:
            if dim != query.size or not Path(path).is_file():
                continue
            vector = np.frombuffer(blob, dtype="<f4", count=dim)
            score = float(vector @ query)
            if path not in best or score > best[path]["score"]:
                best[path] = {"path": path, "page": page, "snippet": content, "score": score}
        return sorted(best.values(), key=lambda r: (-r["score"], r["path"]))[:top_k]

    def count(self, kind, model):
        return self.con.execute("SELECT COUNT(*) FROM files WHERE kind=? AND model=?",
                                (kind, model)).fetchone()[0]
