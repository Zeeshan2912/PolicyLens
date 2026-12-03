import sqlite3
from contextlib import closing

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel
from .answer import Answer, answer
from .index import DB, Document, read
from .search import Clarify, Query, search

app = FastAPI(title="PolicyLens")


class RankedClause(Document):
    id: str
    section: str
    heading: str
    page: int | None
    excerpt: str
    date: str
    lex_rank: int | None
    dense_rank: int | None
    dense_cosine: float | None
    fusion_rank: int | None
    final_rank: int
    score: float


class SearchResult(BaseModel):
    snapshot: str
    dates: list[str]
    filters: dict[str, str | None]
    hits: list[RankedClause]
    debug: dict[str, list[RankedClause]]
    candidates: dict[str, dict[str, int]]
    timings_ms: dict[str, float]


@app.get("/health")
def health():
    try:
        snapshot, chunks, vec = read()
        return dict(snapshot=snapshot, clauses=len(chunks), dense=vec is not None)
    except (RuntimeError, sqlite3.Error) as e:
        raise HTTPException(503, str(e)) from e


def run(fn, q):
    try:
        return fn(q)
    except Clarify as e:
        raise HTTPException(422, str(e)) from e
    except (RuntimeError, OSError, ImportError) as e:
        raise HTTPException(503, str(e)) from e


@app.post("/search", response_model=SearchResult)
def search_endpoint(q: Query):
    return run(search, q)


@app.post("/answer", response_model=Answer)
def answer_endpoint(q: Query):
    return run(answer, q)


@app.get("/source/{snapshot}/{name}")
def source(snapshot: str, name: str):
    if not DB.exists():
        raise HTTPException(503, "Index unavailable")
    with closing(sqlite3.connect(DB)) as conn:
        row = conn.execute(
            "SELECT bytes FROM documents,manifest WHERE name=? AND snapshot=?",
            (name, snapshot),
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Source or snapshot unavailable")
    return Response(
        row[0], media_type="application/pdf" if name.endswith(".pdf") else "text/plain"
    )
