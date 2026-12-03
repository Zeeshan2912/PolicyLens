import hashlib
import io
import json
import re
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pypdf import PdfReader

from .models import MODELS, embed

DB = Path("state/policies.sqlite")
CORPUS = Path("demo")


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy_id: str = Field(pattern=r"^[A-Z]+-[A-Z]+-[0-9]+$")
    version: int = Field(ge=1)
    title: str = Field(min_length=1)
    region: Literal["Global", "India", "UK"]
    employee: Literal["all", "permanent", "contractor"]
    effective_from: date
    effective_to: date | None = None
    source: str = Field(pattern=r"^[A-Za-z0-9_-]+\.(md|pdf)$")

    @model_validator(mode="after")
    def valid_period(self):
        if self.effective_to and self.effective_to < self.effective_from:
            raise ValueError("Effective dates are reversed")
        return self


def clauses(doc, raw):
    if doc.source.endswith(".md"):
        pages = [(None, raw.decode("utf-8"))]
    else:
        pages = [
            (i, p.extract_text().split("Synthetic company policy")[0])
            for i, p in enumerate(PdfReader(io.BytesIO(raw)).pages, 1)
        ]
    seen = set()
    for page, content in pages:
        pattern = r"^## ([A-Z]+\d+) (.+)$" if page is None else r"^([A-Z]+\d+) (.+)$"
        headings = list(re.finditer(pattern, content, re.M))
        if not headings:
            raise ValueError(f"Missing clause headings in {doc.source} page {page}")
        for i, h in enumerate(headings):
            section, heading = h.groups()
            end = headings[i + 1].start() if i + 1 < len(headings) else len(content)
            excerpt = " ".join(content[h.end() : end].split())
            if section in seen or not excerpt:
                raise ValueError(f"Duplicate or empty clause {section} in {doc.source}")
            seen.add(section)
            yield dict(
                **doc.model_dump(mode="json"),
                section=section,
                heading=heading,
                page=page,
                excerpt=excerpt,
                id=f"{doc.policy_id}@{doc.version}/{section}",
            )


def passage(c):
    return (
        f"{c['policy_id']} {c['region']} {c['title']} > {c['heading']}. {c['excerpt']}"
    )


def ingest(root=CORPUS, db=DB, dense=None, force=False):
    docs = [
        Document(**d) for d in json.loads((root / "manifest.json").read_text("utf-8"))
    ]
    if not docs or len({d.source for d in docs}) != len(docs):
        raise ValueError("Empty corpus or duplicate source path")
    for i, a in enumerate(docs):
        for b in docs[:i]:
            if a.policy_id != b.policy_id:
                continue
            if a.version == b.version:
                raise ValueError("Duplicate policy version")
            if (
                a.region == b.region
                and a.employee == b.employee
                and max(a.effective_from, b.effective_from)
                <= min(a.effective_to or date.max, b.effective_to or date.max)
            ):
                raise ValueError("Overlapping effective dates")
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db, timeout=120)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS manifest (snapshot TEXT, dense INTEGER)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS documents (name TEXT PRIMARY KEY, bytes BLOB)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, metadata TEXT, vector BLOB)"
        )
        old = conn.execute("SELECT * FROM manifest").fetchone()
        dense = bool(old and old[1]) if dense is None else dense
        digest = hashlib.sha256(str((dense, MODELS["dense"], 1)).encode())
        sources = []
        for d in sorted(docs, key=lambda d: d.source):
            raw = (root / d.source).read_bytes()
            digest.update(d.model_dump_json().encode())
            digest.update(hashlib.sha256(raw).digest())
            sources.append((d, raw))
        snapshot = digest.hexdigest()
        if old and old[0] == snapshot and not force:
            return snapshot
        chunks = [c for d, raw in sources for c in clauses(d, raw)]
        vectors = embed([passage(c) for c in chunks]) if dense else [None] * len(chunks)
        for table in ("manifest", "documents", "chunks"):
            conn.execute(f"DELETE FROM {table}")
        conn.executemany(
            "INSERT INTO documents VALUES (?,?)",
            [(d.source, raw) for d, raw in sources],
        )
        conn.executemany(
            "INSERT INTO chunks VALUES (?,?,?)",
            [
                (
                    c["id"],
                    json.dumps(c),
                    v.astype(np.float32).tobytes() if v is not None else None,
                )
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
        conn.execute("INSERT INTO manifest VALUES (?,?)", (snapshot, dense))
        conn.commit()
        return snapshot


def read(db=DB):
    if not db.exists():
        raise RuntimeError("Run python -m policylens ingest first")
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("BEGIN")
        snapshot, dense = conn.execute("SELECT * FROM manifest").fetchone()
        rows = conn.execute("SELECT metadata,vector FROM chunks ORDER BY id").fetchall()
    return (
        snapshot,
        [json.loads(m) for m, _ in rows],
        np.stack([np.frombuffer(v, np.float32) for _, v in rows]) if dense else None,
    )
