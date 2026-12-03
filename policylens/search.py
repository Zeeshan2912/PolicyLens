import calendar
import math
import re
from collections import Counter
from datetime import date
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .index import DB, passage, read
from .models import embed, model

Mode = Literal["bm25", "dense", "hybrid", "rerank"]
MODES = ["bm25", "dense", "hybrid", "rerank"]
DEPTH = 12
DEFAULT_DATE = date(2025, 12, 31)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    as_of: date | None = None
    region: Literal["India", "UK", "Global"] | None = None
    employee: Literal["permanent", "contractor"] | None = None
    mode: Mode = "bm25"
    answer_mode: Literal["extractive", "ollama"] = "extractive"


class Clarify(ValueError):
    pass


MONTH = "|".join(list(calendar.month_name)[1:] + list(calendar.month_abbr)[1:])
DATE = re.compile(
    rf"\b(?:(\d{{4}}-\d{{2}}-\d{{2}})|(\d{{1,2}})\s+({MONTH})\b(?:\s+(\d{{4}}))?|({MONTH})\s+(\d{{1,2}})(?:,?\s+(\d{{4}}))?)",
    re.I,
)


def resolve(q):
    matches = list(DATE.finditer(q.question))
    tail = re.sub(r"\bmay\s+(?=I\b|we\b)", "", DATE.sub(" ", q.question), flags=re.I)
    if re.search(
        rf"\b(?:{MONTH}|today|yesterday|tomorrow|previously|(?:last|next|this) (?:week|month|year|quarter|summer|winter)|(?:19|20)\d\d)\b|\d[/-]\d",
        tail,
        re.I,
    ):
        raise Clarify("Give an exact booking date, for example 2025-07-15.")
    years = {m[4] or m[7] or m[1][:4] for m in matches if m[4] or m[7] or m[1]}
    dates = []
    try:
        for m in matches:
            if m[1]:
                d = date.fromisoformat(m[1])
            else:
                y = (
                    m[4]
                    or m[7]
                    or (
                        next(iter(years))
                        if len(matches) == 2 and len(years) == 1
                        else None
                    )
                )
                if not y:
                    raise Clarify("Include the year with the booking date.")
                month = list(calendar.month_abbr).index((m[3] or m[5])[:3].title())
                d = date(int(y), month, int(m[2] or m[6]))
            if d not in dates:
                dates.append(d)
    except ValueError as e:
        raise Clarify("Provide a valid date including the year.") from e
    if len(dates) > 2 or (q.as_of and dates and dates != [q.as_of]):
        raise Clarify(
            "The dates conflict. Clear the as-of control or specify one consistent date."
        )
    comparison = re.search(
        r"\b(compare|between|changed?|difference|versus|vs)\b", q.question, re.I
    )
    if len(dates) == 2 and not comparison:
        raise Clarify(
            "Give the applicable booking date, or explicitly ask to compare the two dates."
        )
    if len(dates) < 2 and comparison:
        raise Clarify("Provide both dates to compare.")
    return [d.isoformat() for d in dates or [q.as_of or DEFAULT_DATE]]


def scopes(q):
    names = [
        name
        for name, pattern in [
            ("India", r"\bindia(?:n)?\b"),
            ("UK", r"\b(?:uk|united kingdom|british)\b"),
        ]
        if re.search(pattern, q.question, re.I)
    ]
    workers = [
        name
        for name in ["contractor", "permanent"]
        if re.search(rf"\b{name}s?\b", q.question, re.I)
    ]
    if (
        len(names) > 1
        or (q.region and names and q.region not in names)
        or len(workers) > 1
        or (q.employee and workers and q.employee not in workers)
    ):
        raise Clarify(
            "The question and scope specify incompatible applicability. Select one scope."
        )
    return dict(
        region=q.region or next(iter(names), None),
        employee=q.employee or next(iter(workers), None),
    )


def tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def bm25(question, docs):
    bags = [Counter(tokens(passage(c))) for c in docs]
    avg = sum(b.total() for b in bags) / max(1, len(bags))
    scores = Counter()
    for term in set(tokens(question)):
        df = sum(term in b for b in bags)
        idf = math.log1p((len(bags) - df + 0.5) / (df + 0.5))
        for i, b in enumerate(bags):
            if term in b:
                scores[i] += (
                    idf
                    * b[term]
                    * 2.2
                    / (b[term] + 1.2 * (0.25 + 0.75 * b.total() / avg))
                )
    return scores


def fuse(*rankings):
    scores = Counter()
    for ranking in rankings:
        for pos, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (60 + pos)
    return scores


def ordered(scores, docs):
    return sorted(scores, key=lambda i: (-scores[i], docs[i]["id"]))


def search(q, db=DB):
    dates, filters = resolve(q), scopes(q)
    started = perf_counter()
    snapshot, chunks, vectors = read(db)
    if q.mode != "bm25" and vectors is None:
        raise RuntimeError(
            "Dense index unavailable. Run python -m policylens ingest --dense."
        )
    query_vector = embed([q.question])[0] if q.mode != "bm25" else None
    periods, counts, rerank_ms = {}, {}, 0.0
    for d in dates:
        indices = [
            i
            for i, c in enumerate(chunks)
            if c["effective_from"] <= d <= (c["effective_to"] or "9999")
            and (not filters["region"] or c["region"] in ("Global", filters["region"]))
            and (
                not filters["employee"] or c["employee"] in ("all", filters["employee"])
            )
        ]
        docs = [chunks[i] for i in indices]
        lex = bm25(q.question, docs) if q.mode != "dense" else {}
        sem = (
            dict(enumerate(vectors[indices] @ query_vector))
            if docs and query_vector is not None
            else {}
        )
        a, b = ordered(lex, docs)[:DEPTH], ordered(sem, docs)[:DEPTH]
        scores = lex if q.mode == "bm25" else sem if q.mode == "dense" else fuse(a, b)
        fused = ordered(scores, docs)[:DEPTH]
        final = fused
        cross = {}
        if q.mode == "rerank" and fused:
            start = perf_counter()
            values = model("rerank").predict(
                [(q.question, passage(docs[i])) for i in fused], show_progress_bar=False
            )
            cross = dict(zip(fused, map(float, np.atleast_1d(values))))
            final = ordered(cross, docs)
            rerank_ms += (perf_counter() - start) * 1000

        def rank(i, seq):
            return seq.index(i) + 1 if i in seq else None

        periods[d] = [
            dict(
                **docs[i],
                date=d,
                lex_rank=rank(i, a),
                dense_rank=rank(i, b),
                dense_cosine=float(sem[i]) if i in sem else None,
                fusion_rank=rank(i, fused) if q.mode in ("hybrid", "rerank") else None,
                final_rank=j,
                score=float(cross.get(i, scores[i])),
            )
            for j, i in enumerate(final, 1)
        ]
        counts[d] = dict(
            eligible=len(docs),
            lexical=len(docs) if q.mode != "dense" else 0,
            dense=len(sem),
            reranked=len(cross),
        )
    hits = [
        rows[i] for i in range(DEPTH) for rows in periods.values() if i < len(rows)
    ][:5]
    return dict(
        snapshot=snapshot,
        dates=dates,
        filters=filters,
        hits=hits,
        debug=periods,
        candidates=counts,
        timings_ms=dict(
            retrieval=(perf_counter() - started) * 1000 - rerank_ms,
            reranking=rerank_ms,
            generation=0.0,
        ),
    )
