"""Run both answer modes on each frozen dense top five. Requires local Ollama."""

import argparse
import hashlib
import json
import platform
import urllib.request
from pathlib import Path

import numpy as np

from policylens.answer import answer
from policylens.index import read
from policylens.models import MODELS
from policylens.search import Query, search


def server_info(endpoint):
    with urllib.request.urlopen(
        "http://127.0.0.1:11434/api/" + endpoint, timeout=5
    ) as r:
        return json.load(r)


def condition_checks(answer, gold, rubric):
    checks = []
    for date, clause in gold:
        if clause not in rubric:
            continue
        citation = next(
            (
                c
                for c in answer.citations
                if c.date == date and f"{c.policy_id}@{c.version}/{c.section}" == clause
            ),
            None,
        )
        prefix = f"{date} [{citation.evidence_id}] " if citation else None
        line = next(
            (
                s[len(prefix) :]
                for s in answer.text.splitlines()
                if prefix and s.startswith(prefix)
            ),
            "",
        )
        missing = [p for p in rubric[clause] if p.casefold() not in line.casefold()]
        direct = line
        if citation and citation.evidence_id in answer.quoted_conditions:
            direct = line.removesuffix(
                "  Source wording: "
                + " ".join(answer.quoted_conditions[citation.evidence_id])
            )
        missing_direct = [
            p for p in rubric[clause] if p.casefold() not in direct.casefold()
        ]
        checks.append(
            dict(
                date=date,
                clause=clause,
                missing=missing,
                missing_before_quotes=missing_direct,
            )
        )
    return checks


def measure(q, evidence, gold, sources, rubric):
    a = answer(q, evidence)
    facts = {}
    resolved = []
    ranked = {(h["date"], h["id"]) for h in evidence["hits"]}
    for c in a.citations:
        key = (c.date, f"{c.policy_id}@{c.version}/{c.section}")
        prefix = f"{c.date} [{c.evidence_id}] "
        claims = [
            line[len(prefix) :]
            for line in a.text.splitlines()
            if line.startswith(prefix)
        ]
        source = sources.get(key[1], {})
        resolved.append(
            key in ranked
            and len(claims) == 1
            and all(
                getattr(c, field) == source.get(field)
                for field in ("excerpt", "source", "page")
            )
        )
        facts[key] = (c.excerpt, claims[0] if len(claims) == 1 else "")
    exact_source = set(facts) == set(gold) and all(resolved)
    matches = all(fact in facts.get(key, ("", ""))[1] for key, fact in gold.items())
    supported = (
        exact_source
        and matches
        and all(fact in facts[key][0] for key, fact in gold.items())
    )
    return dict(
        answer=a.model_dump(),
        resolved=resolved,
        exact_sources=exact_source if gold else None,
        required_facts=matches if gold else None,
        supported_facts=supported if gold else None,
        conditions=condition_checks(a, gold, rubric),
    )


def summarize(rows, mode):
    pos = [r for r in rows if r["gold"]]
    neg = [r for r in rows if not r["gold"]]
    answers = [r[mode]["answer"] for r in rows]
    times = [a["timings_ms"]["generation"] for a in answers]
    called = [t for t in times if t > 0]
    cites = [ok for r in rows for ok in r[mode]["resolved"]]
    checks = [check for r in rows for check in r[mode]["conditions"]]

    def ratio(n, total):
        return f"{n}/{total}"

    def percentiles(values):
        return (
            [round(float(v), 1) for v in np.percentile(values, [50, 95])]
            if values
            else None
        )

    metrics = {
        key: ratio(sum(r[mode][key] for r in pos), len(pos))
        for key in ("required_facts", "exact_sources", "supported_facts")
    }
    return dict(
        **metrics,
        complete_before_quotes=ratio(
            sum(not c["missing_before_quotes"] for c in checks), len(checks)
        ),
        complete_condition_sets=ratio(
            sum(not c["missing"] for c in checks), len(checks)
        ),
        resolved_citations=ratio(sum(cites), len(cites)),
        declined_unanswerable=ratio(
            sum(r[mode]["answer"]["status"] == "insufficient evidence" for r in neg),
            len(neg),
        ),
        declined_answerable=ratio(
            sum(r[mode]["answer"]["status"] == "insufficient evidence" for r in pos),
            len(pos),
        ),
        calls=len(called),
        genuine=sum(a["answer_mode"] == "ollama" for a in answers),
        fallbacks=sum(a["answer_mode"] == "extractive fallback" for a in answers),
        generation_ms_all_p50_p95=percentiles(times),
        generation_ms_calls_p50_p95=percentiles(called),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["all", "dev", "held"], default="all")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    labels = Path("benchmark/queries.json")
    items = [
        i for i in json.loads(labels.read_text()) if args.split in ("all", i["split"])
    ]
    rubric = json.loads(Path("benchmark/conditions.json").read_text())
    snap, chunks, _ = read()
    sources = {c["id"]: c for c in chunks}
    tag = next(m for m in server_info("tags")["models"] if m["name"] == "qwen2.5:0.5b")
    metadata = dict(
        snapshot=snap,
        labels_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
        dense=MODELS["dense"],
        ollama=server_info("version")["version"],
        model=tag["name"],
        digest=tag["digest"],
        python=platform.python_version(),
        platform=platform.platform(),
    )
    rows = []
    for item in items:
        query = Query(question=item["question"], mode="dense")
        result = search(query)
        if result["snapshot"] != snap:
            raise RuntimeError("Index changed during benchmark")
        row = dict(**item, ranked=[(h["date"], h["id"]) for h in result["hits"]])
        gold = {(g["date"], g["id"]): g["fact"] for g in item["gold"]}
        for mode in ("extractive", "ollama"):
            row[mode] = measure(
                query.model_copy(update={"answer_mode": mode}),
                result,
                gold,
                sources,
                rubric,
            )
        rows.append(row)
    summary = {
        split: {
            mode: summarize(
                [r for r in rows if split == "all" or r["split"] == split], mode
            )
            for mode in ("extractive", "ollama")
        }
        for split in (("all", "dev", "held") if args.split == "all" else (args.split,))
    }
    out = args.out or Path("reports") / (
        "dense-generation.json"
        if args.split == "all"
        else f"dense-generation-{args.split}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dict(metadata=metadata, summary=summary, queries=rows), indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
