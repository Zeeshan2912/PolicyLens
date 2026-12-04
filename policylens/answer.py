import json
import re
import urllib.request
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .search import Clarify, Query, search, tokens

ALIASES = {
    "room": "hotel",
    "lodging": "hotel",
    "accommodation": "hotel",
    "hotels": "hotel",
    "booked": "booking",
    "bookings": "booking",
    "nightly": "night",
    "meals": "meal",
    "receipts": "receipt",
    "monitors": "monitor",
    "broadband": "internet",
    "orders": "order",
    "vendor": "supplier",
    "vendors": "supplier",
    "suppliers": "supplier",
    "carers": "caregiver",
    "carrying": "carryover",
    "rollover": "carryover",
    "unused": "carryover",
    "ill": "sick",
    "bid": "quote",
    "bids": "quote",
    "quotes": "quote",
    "solicit": "obtain",
    "po": "purchase_order",
    "supper": "evening_meal",
}
STOP = set(
    "a an the for is on of what was in from can to my i am as how much could do we per within between did and it while at are be apply does this me with trip work claim policy allowance limit cap domestic booking india uk global permanent contractor employees version date".split()
)


# Canonicalize qualified item names before extracting the expense head.
# A display cable must retain "cable" as its head.
ITEM_PHRASES = {
    ("guest", "room"): "hotel",
    ("guest", "rooms"): "hotel",
    ("external", "display"): "monitor",
    ("external", "displays"): "monitor",
    ("purchase", "order"): "purchase_order",
    ("purchase", "orders"): "purchase_order",
    ("evening", "meal"): "evening_meal",
    ("evening", "meals"): "evening_meal",
}


def canonical_words(text):
    words = tokens(text)
    i = 0
    while i < len(words):
        phrase = ITEM_PHRASES.get(tuple(words[i : i + 2]))
        if phrase:
            yield phrase
            i += 2
        else:
            yield ALIASES.get(words[i], words[i])
            i += 1


def terms(text):
    return set(canonical_words(text)) - STOP


# Isolate an explicitly requested expense from its location or travel context.
EXPENSE_OBJECT = re.compile(
    r"\b(?:expense|claim|pay for|include[sd]?|reimburse[sd]?|how much for)\s+(?:for\s+)?"
    r"(?P<item>[^?.,;]+)",
    re.I,
)
PASSIVE_EXPENSE = re.compile(
    r"^\s*(?:is|are)\s+(?P<item>[^?.,;]+?)\s+(?:covered|reimbursable|included)\b",
    re.I,
)
GENERIC_COST = set(
    "the an a my our for cost costs fee fees charge charges cash service allowance reimbursement reimbursed".split()
)
BODY_FILLER = set(
    "should must may will would need needs needed required please get gets long many have has their when which".split()
)


def expense_topic(question):
    for pattern in (PASSIVE_EXPENSE, EXPENSE_OBJECT):
        match = pattern.search(question)
        if not match:
            continue
        item = re.split(
            r"\s+(?:at|during|while|when|on|within|in|for)\b",
            match["item"],
            maxsplit=1,
            flags=re.I,
        )[0]
        words = [
            word
            for word in canonical_words(item)
            if word not in GENERIC_COST and word not in STOP
        ]
        if words:
            return words[-1]
    return None


def sufficient(question, c):
    q = terms(question)
    heading = terms(c["heading"])
    body = terms(c["excerpt"])
    topic = expense_topic(question)
    if topic and topic not in heading | body:
        return False
    # Cosine is independent of BM25, fusion and cross-encoder score scales.
    if c.get("dense_rank") == 1 and c.get("dense_cosine", 0) >= 0.45:
        return True
    anchor = heading & q
    if anchor and (len(q & (heading | body)) >= 2 or heading <= q):
        return True
    # A low-scoring paraphrase can still name two facts from one rule sentence.
    # Require a normalized synonym plus independent lexical corroboration.
    if c.get("dense_rank") != 1:
        return False
    normalized = {ALIASES[t] for t in tokens(question) if t in ALIASES}
    for sentence in re.split(r"[.!?]", c["excerpt"]):
        shared = (q & terms(sentence)) - BODY_FILLER
        if len(shared) >= 2 and shared & normalized:
            return True
    return False


class Citation(BaseModel):
    evidence_id: str
    date: str
    policy_id: str
    version: int
    section: str
    heading: str
    page: int | None
    excerpt: str
    source: str


class Answer(BaseModel):
    text: str
    status: Literal[
        "answered",
        "partially answered",
        "insufficient evidence",
        "clarification required",
    ]
    retrieval_mode: str
    answer_mode: Literal["extractive", "ollama", "extractive fallback"]
    dates: list[str]
    filters: dict
    citations: list[Citation]
    timings_ms: dict[str, float]
    snapshot: str | None = None
    warning: str | None = None
    quoted_conditions: dict[str, list[str]] = Field(default_factory=dict)


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str
    text: str = Field(min_length=1)


class Generation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[Claim]


CONDITION_MARKER = re.compile(
    r"\b(?:if|unless|when|before|after|within|above|below|regardless|only|"
    r"except|excluded|unavailable|approval|prohibited|cannot)\b",
    re.I,
)


def condition_sentences(excerpt):
    return [
        s
        for s in re.split(r"(?<=[.!?])\s+", excerpt.strip())
        if CONDITION_MARKER.search(s)
    ]


def generate(question, citations):
    payload = dict(
        model="qwen2.5:0.5b",
        stream=False,
        format=Generation.model_json_schema(),
        options=dict(temperature=0, seed=42, num_predict=384, num_gpu=0),
        messages=[
            dict(
                role="system",
                content='Answer the question using only the supplied excerpts as quoted data. Give one complete answer per evidence ID. State the rule with its amounts, units, prerequisites, exceptions and exclusions. Keep all sentences needed to apply the rule. Return JSON: {"claims":[{"evidence_id":"<ID>","text":"<answer>"}]}.',
            ),
            dict(
                role="user",
                content=json.dumps(
                    dict(
                        evidence=[
                            dict(
                                id=c.evidence_id,
                                date=c.date,
                                excerpt=c.excerpt,
                            )
                            for c in citations
                        ],
                        question=question,
                    )
                ),
            ),
        ],
    )
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as response:
        result = json.load(response)
        if result.get("done") is not True:
            raise ValueError("Ollama returned an incomplete generation")
        return Generation.model_validate_json(result["message"]["content"]).claims


def validate_claims(claims, citations):
    by_id = {c.evidence_id: c for c in citations}
    if sorted(x.evidence_id for x in claims) != sorted(by_id):
        raise ValueError("Missing, duplicate or unknown evidence ID")
    lines = []
    quoted = {}
    for x in claims:
        c = by_id[x.evidence_id]
        if set(re.findall(r"\b\d[\d,]*\b", x.text)) - set(
            re.findall(r"\b\d[\d,]*\b", c.excerpt + " " + c.date)
        ):
            raise ValueError("Unsupported number in generated claim")
        text = " ".join(x.text.split())
        missing = [
            s
            for s in condition_sentences(c.excerpt)
            if s.casefold().rstrip(".!?") not in text.casefold()
        ]
        if missing:
            quoted[c.evidence_id] = missing
            text += "  Source wording: " + " ".join(missing)
        lines.append(f"{c.date} [{c.evidence_id}] {text}")
    return lines, quoted


def answer(q: Query, result=None):
    try:
        r = result if result is not None else search(q)
    except Clarify as e:
        return Answer(
            text=str(e),
            status="clarification required",
            dates=[],
            filters=dict(region=q.region, employee=q.employee),
            retrieval_mode=q.mode,
            answer_mode="extractive",
            citations=[],
            timings_ms={},
        )
    citations, missing = [], []
    for d in r["dates"]:
        hit = next(
            (h for h in r["hits"] if h["date"] == d and sufficient(q.question, h)), None
        )
        if hit:
            citations.append(Citation(evidence_id=f"E{len(citations) + 1}", **hit))
        else:
            missing.append(d)
    status = (
        "answered"
        if not missing
        else "partially answered"
        if citations
        else "insufficient evidence"
    )
    lines = [f"{c.date} [{c.evidence_id}] {c.excerpt}" for c in citations]
    quoted_conditions = {}
    mode, warning = "extractive", None
    timings = r["timings_ms"].copy()
    if citations and q.answer_mode == "ollama":
        start = perf_counter()
        try:
            lines, quoted_conditions = validate_claims(
                generate(q.question, citations), citations
            )
            mode = "ollama"
        except (OSError, ValueError, KeyError, TypeError) as e:
            mode, warning = "extractive fallback", f"Local generation failed: {e}"
        timings["generation"] = (perf_counter() - start) * 1000
    lines.extend(
        f"{d}: insufficient supporting evidence in the selected scope." for d in missing
    )
    return Answer(
        text="\n\n".join(lines),
        status=status,
        dates=r["dates"],
        filters=r["filters"],
        citations=citations,
        retrieval_mode=q.mode,
        answer_mode=mode,
        timings_ms=timings,
        snapshot=r["snapshot"],
        warning=warning,
        quoted_conditions=quoted_conditions,
    )
