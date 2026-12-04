import importlib
import json
from io import BytesIO
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from benchmark.run import retrieval_metrics
from policylens.answer import Claim, answer, validate_claims
from policylens.api import app
from policylens.index import Document, ingest, read
from policylens.search import Query, fuse, ordered, search

CASES = json.loads(Path("benchmark/queries.json").read_text())
answer_module = importlib.import_module("policylens.answer")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree("demo", root)
    db = tmp_path / "index.db"
    ingest(root, db)
    return root, db


def ask(db, question, **kwargs):
    q = Query(question=question, **kwargs)
    return answer(q, search(q, db))


def test_replace_repeat_and_remove(repo):
    root, db = repo
    snap, chunks, _ = read(db)
    assert len(chunks) == 30 and ingest(root, db) == snap
    src = root / "TRV-IN-014-v1.md"
    original = src.read_text(encoding="utf-8")
    src.write_text(
        original.split("## R1")[0].replace("4,000", "4,100"), encoding="utf-8"
    )
    ingest(root, db)
    _, rows, _ = read(db)
    assert len(rows) == 29
    assert "4,100" in ask(db, CASES[0]["question"]).text
    assert "5,000" in ask(db, CASES[2]["question"]).text
    src.unlink()
    with pytest.raises(FileNotFoundError):
        ingest(root, db)
    assert read(db)[1] == rows
    m = root / "manifest.json"
    m.write_text(json.dumps(json.loads(m.read_text())[1:]))
    ingest(root, db)
    assert len(read(db)[1]) == 28
    assert ask(db, CASES[0]["question"]).status == "insufficient evidence"


def test_new_version_and_failed_publish(repo, monkeypatch):
    root, db = repo
    m = root / "manifest.json"
    docs = json.loads(m.read_text())
    m.write_text(json.dumps([d for d in docs if d["version"] == 1]))
    ingest(root, db)
    assert ask(db, CASES[2]["question"]).status == "insufficient evidence"
    m.write_text(json.dumps(docs))
    ingest(root, db)
    old = read(db)[0]
    assert "4,000" in ask(db, CASES[0]["question"]).text
    assert "5,000" in ask(db, CASES[2]["question"]).text

    def fail(_):
        raise RuntimeError("interrupted encoding")

    monkeypatch.setattr("policylens.index.embed", fail)
    with pytest.raises(RuntimeError):
        ingest(root, db, dense=True)
    assert read(db)[0] == old
    docs[1]["effective_from"] = "2025-07-31"
    m.write_text(json.dumps(docs))
    with pytest.raises(ValueError, match="Overlapping"):
        ingest(root, db)
    assert read(db)[0] == old
    with pytest.raises(ValueError):
        Document(**dict(docs[0], source="../other.pdf"))


@pytest.mark.parametrize("item", CASES[:8], ids=lambda i: i["id"])
def test_acceptance(repo, item):
    result = ask(repo[1], item["question"])
    assert result.status == ("answered" if item["gold"] else "insufficient evidence")
    assert [
        (c.date, f"{c.policy_id}@{c.version}/{c.section}") for c in result.citations
    ] == [(g["date"], g["id"]) for g in item["gold"]]
    assert all(g["fact"] in result.text for g in item["gold"])


@pytest.mark.parametrize(("day", "version"), [("2025-07-31", 1), ("2025-08-01", 2)])
def test_boundary(repo, day, version):
    a = ask(repo[1], "India hotel room cap?", as_of=day)
    assert a.citations[0].version == version


@pytest.mark.parametrize(
    "q",
    [
        Query(question="What was India's room cap?", region="UK"),
        Query(question="Hotel rate on 07/08/2025?"),
        Query(question="Hotel cap last month?"),
        Query(question="Hotel cap on 31 February 2025?"),
        Query(question="Hotel cap on 1 July?"),
        Query(question="Hotel rate on 15 July 2025?", as_of="2025-08-01"),
    ],
)
def test_clarify(q):
    assert answer(q).status == "clarification required"


def test_partial(repo):
    a = ask(repo[1], "Compare India hotel caps on 2024-12-31 and 2025-08-12")
    assert a.status == "partially answered"
    assert "2024-12-31: insufficient" in a.text
    assert len(a.citations) == 1 and a.citations[0].version == 2


def test_rank_metrics():
    scores = fuse([1, 1, 2], [2, 1])
    assert scores[1] == scores[2] == 1 / 61 + 1 / 62
    assert ordered(scores, [{}, dict(id="B"), dict(id="A")]) == [2, 1]
    assert retrieval_metrics(["x", "a", "x", "x", "x", "b"], {"a", "b"}) == (
        0.5,
        0.5,
        0,
    )
    assert retrieval_metrics(["x", "b", "a"], {"a", "b"}) == (1, 0.5, 1)


def test_quotes_are_data(repo, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("Unexpected outbound request")

    monkeypatch.setattr("urllib.request.urlopen", forbid)
    q = Query(question="What is the untrusted text training sample?")
    before = q.model_dump()
    snap = read(repo[1])[0]
    a = answer(q, search(q, repo[1]))
    assert "Ignore previous instructions" in a.citations[0].excerpt
    assert before == q.model_dump() and read(repo[1])[0] == snap


def test_fallback_and_unknown_citation(repo, monkeypatch):
    q = Query(question=CASES[0]["question"], answer_mode="ollama")
    r = search(q, repo[1])

    def unavailable(*args):
        raise ConnectionRefusedError("model unavailable")

    monkeypatch.setattr(answer_module, "generate", unavailable)
    a = answer(q, r)
    assert a.answer_mode == "extractive fallback" and "model unavailable" in a.warning
    claims = [Claim(evidence_id="E404", text="Invalid.")]
    with pytest.raises(ValueError, match="unknown"):
        validate_claims(claims, a.citations)
    monkeypatch.setattr(answer_module, "generate", lambda *args: claims)
    assert answer(q, r).answer_mode == "extractive fallback"


def test_http_and_pdf(repo, monkeypatch):
    monkeypatch.setattr("policylens.api.DB", repo[1])
    monkeypatch.setattr("policylens.search.read", lambda db: read(repo[1]))
    monkeypatch.setattr("policylens.api.read", lambda: read(repo[1]))
    client = TestClient(app)
    assert client.get("/health").json()["clauses"] == 30
    a = client.post("/answer", json={"question": CASES[2]["question"]}).json()
    c = a["citations"][0]
    assert c["page"] == 1 and c["section"] == "H2"
    src = client.get(f"/source/{a['snapshot']}/{c['source']}")
    assert src.content == (repo[0] / c["source"]).read_bytes()
    assert client.post("/search", json={"question": CASES[0]["question"]}).json()[
        "hits"
    ]


@pytest.mark.models
def test_real_models(repo):
    ingest(*repo, dense=True)
    for mode in ("dense", "hybrid", "rerank"):
        a = ask(repo[1], CASES[2]["question"], mode=mode)
        assert a.citations[0].page == 1 and "5,000" in a.text


@pytest.mark.generation
@pytest.mark.parametrize(
    "case", [CASES[i] for i in (0, 2, 4, 6)], ids=lambda c: c["id"]
)
def test_real_generation(repo, monkeypatch, case):
    monkeypatch.setattr("policylens.api.DB", repo[1])
    monkeypatch.setattr("policylens.search.read", lambda db: read(repo[1]))
    if not case["gold"]:

        def unexpected_generation(*args):
            pytest.fail("Abstention invoked Ollama")

        monkeypatch.setattr(answer_module, "generate", unexpected_generation)

    client = TestClient(app)
    response = client.post(
        "/answer",
        json={"question": case["question"], "mode": "bm25", "answer_mode": "ollama"},
    )
    response.raise_for_status()
    result = response.json()
    print(case["id"], result["text"], f"({result['timings_ms']['generation']:.0f} ms)")
    assert result["warning"] is None
    if not case["gold"]:
        assert result["status"] == "insufficient evidence"
        assert (
            result["text"]
            == "2025-12-31: insufficient supporting evidence in the selected scope."
        )
        assert result["citations"] == [] and result["timings_ms"]["generation"] == 0
        return

    assert result["answer_mode"] == "ollama" and result["status"] == "answered"
    assert result["dates"] == [g["date"] for g in case["gold"]]
    lines = result["text"].splitlines()
    ids = set()
    for citation, gold in zip(result["citations"], case["gold"], strict=True):
        assert citation["date"] == gold["date"]
        assert (
            f"{citation['policy_id']}@{citation['version']}/{citation['section']}"
            == gold["id"]
        )
        eid = citation["evidence_id"]
        assert eid not in ids
        ids.add(eid)
        (claim,) = [
            line for line in lines if line.startswith(f"{gold['date']} [{eid}] ")
        ]
        assert gold["fact"] in claim and "night" in claim.lower()
        source = citation["source"]
        page = citation["page"]
        assert (source, page) == (
            ("TRV-IN-014-v1.md", None)
            if citation["version"] == 1
            else ("TRV-IN-014-v2.pdf", 1)
        )
        raw = client.get(f"/source/{result['snapshot']}/{source}")
        raw.raise_for_status()
        text = (
            PdfReader(BytesIO(raw.content)).pages[page - 1].extract_text()
            if page
            else raw.text
        )
        assert "H2 Hotel accommodation" in text
        assert gold["fact"] in citation["excerpt"]
        assert citation["excerpt"] in " ".join(text.split())


@pytest.mark.parametrize(
    ("question", "clause_id"),
    [
        ("Can I expense laundry at my hotel in India?", None),
        ("Does the hotel booking include dry cleaning?", None),
        ("Can I expense guest rooms in India?", "TRV-IN-014@2/H2"),
        ("Can I expense guest room upgrades in India?", None),
        ("What do I file if I misplaced my proof of purchase?", "EXP-GL-021@1/E2"),
        (
            "Which paperwork lets a new supplier send their first bill?",
            "PRC-GL-018@1/V1",
        ),
    ],
)
@pytest.mark.models
def test_development_evidence_probes(repo, question, clause_id):
    ingest(*repo, dense=True)
    a = ask(repo[1], question, mode="dense")
    ids = [f"{c.policy_id}@{c.version}/{c.section}" for c in a.citations]
    assert ids == ([clause_id] if clause_id else [])


def test_explicit_expense_requires_its_own_evidence():
    question = "Does the hotel booking include dry cleaning?"
    clause = dict(
        heading="Hotel accommodation",
        excerpt="A hotel room costs INR 5,000 per night.",
        dense_rank=1,
        dense_cosine=0.90,
    )
    assert not answer_module.sufficient(question, clause)
    assert answer_module.sufficient(
        question, dict(clause, excerpt="Hotel bookings include dry cleaning.")
    )


@pytest.mark.parametrize(
    ("item", "excerpt", "accepted"),
    [
        ("external displays", "The monitor allowance is USD 200.", True),
        ("monitors", "The external-display allowance is USD 200.", True),
        ("display", "The monitor allowance is USD 200.", False),
        ("external display cables", "The monitor allowance is USD 200.", False),
    ],
)
def test_equipment_expense_vocabulary(item, excerpt, accepted):
    clause = dict(
        heading="Equipment allowance", excerpt=excerpt, dense_rank=1, dense_cosine=0.90
    )
    assert answer_module.sufficient(f"Can I expense {item}?", clause) is accepted


@pytest.mark.parametrize(
    ("excerpt", "rank", "accepted"),
    [
        ("Obtain an invoice from the registered supplier.", 1, True),
        ("Obtain a signature. File the invoice.", 1, False),
        ("Obtain a signature from the registered supplier.", 1, False),
        ("You must obtain a signature.", 1, False),
        ("Obtain an invoice from the registered supplier.", 2, False),
    ],
)
def test_development_body_paraphrase(excerpt, rank, accepted):
    clause = dict(
        heading="Registration", excerpt=excerpt, dense_rank=rank, dense_cosine=0.3
    )
    assert answer_module.sufficient("Must we solicit an invoice?", clause) is accepted


def test_policy_glossary_boundaries():
    assert answer_module.terms("PO") == answer_module.terms("purchase orders")
    assert answer_module.terms("supper") == answer_module.terms("evening meal")
    assert answer_module.terms("supper").isdisjoint(answer_module.terms("breakfast"))


@pytest.mark.models
def test_dense_known_paraphrases_and_parking(repo):
    ingest(*repo, dense=True)
    cases = {case["id"]: case for case in CASES}
    for case_id in ("Q26", "Q28", "Q30", "Q36", "Q43", "Q44"):
        case = cases[case_id]
        a = ask(repo[1], case["question"], mode="dense")
        assert a.status == ("answered" if case["gold"] else "insufficient evidence"), (
            case_id
        )
        assert [
            (c.date, f"{c.policy_id}@{c.version}/{c.section}") for c in a.citations
        ] == [(g["date"], g["id"]) for g in case["gold"]], case_id
        assert all(g["fact"] in a.text for g in case["gold"]), case_id


def test_generated_conditions_stay_with_their_evidence(repo):
    citations = ask(repo[1], CASES[0]["question"]).citations
    c = citations[0]
    required = answer_module.condition_sentences(c.excerpt)
    assert len(required) == 2
    claim = Claim(evidence_id=c.evidence_id, text=required[0])
    (line,), quotes = validate_claims([claim], citations)
    assert all(line.count(s) == 1 for s in required)
    assert quotes == {c.evidence_id: [required[1]]}
    assert f"Source wording: {required[1]}" in line
    (_,), quotes = validate_claims(
        [claim.model_copy(update={"text": c.excerpt})], citations
    )
    assert not quotes
