"""Reproduce the frozen synthetic benchmark from the repository root."""

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np

from policylens.answer import answer
from policylens.index import read
from policylens.models import MODELS, model
from policylens.search import MODES, Query, search


def retrieval_metrics(ranked, gold):
    hits = set(ranked[:5]) & set(gold)
    first = next((i for i, id_ in enumerate(ranked[:5], 1) if id_ in gold), None)
    return len(hits) / len(gold), 1 / first if first else 0, int(len(hits) == len(gold))


def evaluate(item, mode, repeats, source):
    q = Query(question=item["question"], mode=mode)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        r = search(q)
        times.append(1000 * (perf_counter() - start))
    a = answer(q, r)
    gold = {(g["date"], g["id"]): g["fact"] for g in item["gold"]}
    ranked = [(h["date"], h["id"]) for h in r["hits"]]
    cited = {(c.date, f"{c.policy_id}@{c.version}/{c.section}"): c for c in a.citations}
    recall, mrr, all_found = (
        retrieval_metrics(ranked, gold) if gold else (None, None, None)
    )
    resolved = all(
        k in ranked and source[k[1]]["excerpt"] == c.excerpt for k, c in cited.items()
    )
    facts = all(
        any(line.startswith(d + " [") and fact in line for line in a.text.splitlines())
        for (d, _), fact in gold.items()
    )
    supported = set(cited) == set(gold) and all(
        fact in cited[k].excerpt for k, fact in gold.items()
    )
    temporal = all(
        h["effective_from"] <= h["date"] <= (h["effective_to"] or "9999")
        for h in r["hits"]
    )
    return dict(
        **item,
        mode=mode,
        ranked=ranked,
        citations=list(cited),
        answer=a.text,
        status=a.status,
        recall=recall,
        mrr=mrr,
        all_found=all_found,
        facts=facts if gold else None,
        support=supported,
        ids_resolve=resolved,
        eligible=temporal,
        correct_periods=set(cited) == set(gold),
        timings_ms=times,
        stages_ms=a.timings_ms,
        candidates=r["candidates"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--split", choices=["dev", "held", "both"], default="both")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    queries = json.loads(Path("benchmark/queries.json").read_text())
    queries = [i for i in queries if args.split == "both" or i["split"] == args.split]
    snap, chunks, _ = read()
    sources = {c["id"]: c for c in chunks}
    args.out.mkdir(exist_ok=True, parents=True)
    rows, lines = (
        [],
        [
            "# PolicyLens synthetic retrieval benchmark",
            "",
            f"Snapshot `{snap}`. {len(set(c['source'] for c in chunks))} documents, {len(chunks)} clauses. Python {platform.python_version()} on {platform.platform()}, {os.getenv('PROCESSOR_IDENTIFIER', platform.machine())}, {os.cpu_count()} logical CPUs.",
            f"Warm search wall time includes SQLite snapshot read, query encoding, filtering and ranking. {args.repeats} repeats/query. Model loads below include first imports where applicable. Two PyTorch CPU threads. Extractive answers only.",
            f"Model revisions: {MODELS}.",
            "",
        ],
    )
    loaded = set()
    for mode in args.modes:
        for kind in (
            ["dense", "rerank"]
            if mode == "rerank"
            else ["dense"]
            if mode != "bm25"
            else []
        ):
            if kind not in loaded:
                start = perf_counter()
                model(kind)
                lines.append(f"- {kind} first load: {perf_counter() - start:.2f} s")
                loaded.add(kind)
        search(Query(question=queries[0]["question"], mode=mode))
        batch = [evaluate(i, mode, args.repeats, sources) for i in queries]
        rows.extend(batch)
        lines.extend(["", f"## {mode}", ""])
        for split in ["dev", "held"]:
            sub = [r for r in batch if r["split"] == split]
            if not sub:
                continue
            pos = [r for r in sub if r["gold"]]
            neg = [r for r in sub if not r["gold"]]
            multi = [r for r in pos if len(r["gold"]) > 1]
            hist = [r for r in pos if r["type"] in ("comparison", "historical")]
            ms = np.percentile([t for r in sub for t in r["timings_ms"]], [50, 95])
            lines.extend(
                [
                    f"**{split}** ({len(pos)} answerable, {len(neg)} unanswerable)",
                    "",
                    f"- Recall@5 {statistics.mean(r['recall'] for r in pos):.3f}, MRR@5 {statistics.mean(r['mrr'] for r in pos):.3f}, all required comparison clauses {sum(r['all_found'] for r in multi)}/{len(multi)}.",
                    f"- Eligible ranked results on {sum(r['eligible'] for r in sub)}/{len(sub)} queries. Correct dated citations in historical/comparison answers {sum(r['correct_periods'] for r in hist)}/{len(hist)}.",
                    f"- Declined unanswerable {sum(r['status'] == 'insufficient evidence' for r in neg)}/{len(neg)}. Fully declined answerable {sum(r['status'] == 'insufficient evidence' for r in pos)}/{len(pos)}. Partial {sum(r['status'] == 'partially answered' for r in pos)}/{len(pos)}.",
                    f"- Required facts in dated answer text {sum(r['facts'] for r in pos)}/{len(pos)}. Exact gold source and supporting facts {sum(r['support'] for r in pos)}/{len(pos)}. Resolvable citation IDs {sum(len(r['citations']) for r in sub if r['ids_resolve'])}/{sum(len(r['citations']) for r in sub)}.",
                    f"- Warm search p50 {ms[0]:.2f} ms, p95 {ms[1]:.2f} ms.",
                    "",
                ]
            )
        failures = [r for r in batch if not r["support"]]
        if failures:
            f = failures[0]
            lines.append(
                f"Observed mismatch {f['id']} ({f['question']}): gold {f['gold']}, retrieved {f['ranked'][:2]}, selected {f['citations']}."
            )
        (args.out / "per-query.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )
        (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(mode, "completed", flush=True)
    versions = {
        p: importlib.metadata.version(p)
        for p in ["numpy", "pydantic", "pypdf", "fastapi", "streamlit"]
    }
    if loaded:
        versions.update(
            {
                p: importlib.metadata.version(p)
                for p in ["torch", "sentence-transformers", "transformers"]
            }
        )
    with (args.out / "summary.md").open("a", encoding="utf-8") as out:
        out.write(f"\nInstalled versions: {versions}\n")


if __name__ == "__main__":
    main()
