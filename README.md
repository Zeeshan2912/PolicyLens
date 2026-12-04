# PolicyLens — Hybrid RAG for Policy Search & Q&A

## Windows quick start

From the repository root, use 64-bit Python 3.11 and PowerShell. The first installation needs internet access. The lightweight demo uses BM25 and extractive answers and runs offline after installation.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m policylens ingest
.\.venv\Scripts\python.exe -m policylens.demo
```

Open [PolicyLens](http://127.0.0.1:8514). Click **Find answer** for the prefilled question, “What was the nightly hotel cap for an India domestic booking on 15 July 2025?” Expect **INR 4,000 per night**, from **TRV-IN-014 v1, §H2 Hotel accommodation**, in [the July source](demo/TRV-IN-014-v1.md). The two services run on loopback ports 8104 and 8514. Ctrl+C stops them. Leave the as-of control empty when using dates in a question.

### Enable all four retrieval modes

In a second PowerShell in the same folder, run the following. The running API picks up the newly published index with its next request. A fresh install can go directly through these steps after creating the virtual environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
.\.venv\Scripts\python.exe -m policylens download
.\.venv\Scripts\python.exe -m policylens ingest --dense
```

**Reproduce the full benchmark after setup** with one command.

```powershell
.\.venv\Scripts\python.exe -m benchmark.run
```

[Original four-mode results by split](reports/summary.md) · [Per-query evidence, counters and timings](reports/per-query.json) · [Frozen synthetic labels](benchmark/queries.json)

### Five-minute demo

1. **0:00–1:00** Run the prefilled July question. Open the Markdown source and locate H2. Point out the rule about booking date versus stay date.
2. **1:00–2:00** Ask “I booked a room for a work trip within India on 15 August 2025. How much per night could I claim?” Expect INR 5,000. Open page 1 of the [revised PDF](demo/TRV-IN-014-v2.pdf) and read H2. Page 2 contains the rail clause.
3. **2:00–3:00** Ask “How did the India domestic hotel cap change between 15 July and 15 August 2025?” Inspect the two date-labelled citations. Repeat with 2024-12-31 and 2025-08-15. The earlier period has no applicable source and the answer is partial.
4. **3:00–4:00** Ask “Can I claim a pet-sitting allowance while travelling?” The system reports insufficient evidence. There is no conclusion about whether reimbursement is prohibited.
5. **4:00–5:00** With models installed, compare BM25 and dense on “On 2025-08-15 what was the Indian lodging limit?” The recorded BM25 run ranked H2 third. Inspect the actual passages in the two columns, then expand the recorded benchmark. Compare the access-log and parking outcomes below.

## Architecture

```mermaid
flowchart LR
  M[Manifest + Markdown / PDF] --> V[Validate scopes and dates]
  V --> C[Extract sections and pages]
  C --> S[(SQLite transaction: originals, clauses, optional vectors, manifest)]
  UI[Streamlit] --> API[FastAPI]
  API --> T[Resolve dates and scope]
  S --> T
  T --> B[BM25]
  T --> D[Exact cosine]
  B --> F[RRF]
  D --> F
  F --> X[Optional cross-encoder]
  B --> G[Evidence gate]
  D --> G
  F --> G
  X --> G
  G --> A[Extractive quotes or local Ollama]
  A --> UI
```

### Sources and index lifecycle

The 15 documents and 46 benchmark questions are fictional. The authoritative [manifest](demo/manifest.json) records one path per version, region, worker class and inclusive effective dates. The extractor supports this corpus's Markdown H1 document title and H2 numbered clauses, and native-text PDFs with a clause header such as H2 at the start of a line on each page. Each chunk carries the document title, clause heading, original rule including its exceptions, and PDF page where applicable. A phrase search can retrieve a whole auditable rule. Very long clauses, nested subheadings, scanned PDFs and cross-page continuations would need richer parsing.

```powershell
.\.venv\Scripts\python.exe -m policylens inspect
.\.venv\Scripts\python.exe -m policylens rebuild --dense
```

Clause keys are policy ID, version and section, for example `TRV-IN-014@2/H2`. Source bytes, metadata, embedding revision and index format contribute to a snapshot digest. Unchanged input skips indexing. A changed version replaces its stale clauses. Keep older versions in the manifest to retain history. Removing a manifest entry removes that version on the next successful ingest. A missing file still listed in the manifest aborts ingestion. Unlisted files are ignored.

SQLite WAL plus a single write transaction publishes the source bytes, metadata, dense vectors and manifest together. Concurrent readers use one read transaction per search. A failed parse, overlap or encoder failure leaves the last commit queryable. An ingest into an existing dense index retains dense indexing by default. Source links request the exact snapshot and filename. A stale link returns 404 after a changed rebuild.

### Retrieval and dates

The default date is **2025-12-31**, a fixed reference point for this synthetic snapshot. Use ISO dates, “15 July 2025”, “July 15, 2025” or a comparison such as “between 15 July and 15 August 2025”. Ambiguous slash dates and conflicting date controls prompt clarification. Date parsing is a bounded English grammar. Region and employee controls narrow the eligible pool for every method. India and UK include global policies, and named employee classes include all-employee clauses. Inferred regional or employee mentions must agree with explicit controls. Unspecified scopes leave the corresponding dimension open.

BM25 tokenizes lowercase alphanumeric terms and computes eligible-pool statistics (k1 1.2, b 0.75). Dense uses normalized float32 MiniLM vectors and exact NumPy dot products. Both see the same policy ID, region, document title, heading and source text. Each method contributes at most 12 candidates per date. For hybrid, a clause receives the sum of `1 / (60 + rank)` for each distinct list in which it occurs, with ranks starting at one. Duplicate entries in a list count once. This lets lexical and semantic scores contribute without score calibration. Ties break by stable clause ID. The optional cross-encoder scores up to 12 fused pairs per date. Each period's final list is interleaved, first rank across dates then second rank, under **one total budget of five**. The debug panel exposes within-period ranks, final scores, pool sizes and actual reranker depth.

### Grounding and local generation

Extractive mode quotes the first sufficient top-five clause per requested date. For supported expense phrasings such as “expense X at Y” and “does Y include X?”, the gate isolates the requested item, strips generic cost words, and requires its normalized head word in the clause heading or excerpt. The question, requested item and clause use the same phrase vocabulary: “external display” and its plural map to “monitor.” An explicit request for an external display cable still needs evidence about cables. A hotel location alone cannot satisfy an explicit parking request. BM25 then uses the existing heading-overlap rule. Modes with embeddings can also accept the first dense hit in that date's eligible pool when its raw cosine is at least **0.45**. Fusion and cross-encoder scores use different scales; neither is used as a cosine. The gate reuses the vector score computed during retrieval. A first-ranked dense passage below the cutoff can also qualify when one rule sentence shares a normalized query synonym and a second distinct content term. Common question words such as “must” do not count toward this check.

On Windows, install Ollama with `winget install --id Ollama.Ollama --exact` and open a new PowerShell in the repository root. If the local service is stopped, run `ollama serve` in another terminal. Pull the model once, then run the live test with output enabled to see each dated answer or abstention and its generation time.

```powershell
ollama pull qwen2.5:0.5b
.\.venv\Scripts\python.exe -m pytest -q -s -m generation
```

Select **ollama** in the UI. Generation sends the question and selected dated excerpts with request-local evidence IDs to the fixed loopback chat endpoint. No tools are exposed. The response schema requires one claim per supplied ID. After validating the claims, PolicyLens checks the matching excerpt for sentences with condition markers such as “before,” “above,” “approval” and “excluded.” If the model omitted the source wording, the renderer appends the sentence under the same ID with a visible “Source wording” label. The API also returns these quotations in `quoted_conditions`, keyed by evidence ID. Unknown, missing or repeated IDs and new numeric literals trigger a labelled extractive fallback. A missing model, refused connection, invalid JSON or 45-second timeout also yields a warning and generation timing. Valid identifiers and numbers alone cannot prove semantic support. The retrieval benchmark uses extractive answers. The paired dense benchmark below evaluates both answer modes on all 46 questions.

### Models and offline operation

- Dense encoder `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, approximately 91 MB.
- Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, approximately 92 MB.
- `policylens download` fetches the tokenizer, configs and safetensors weights into the Hugging Face cache, normally `$HOME\.cache\huggingface\hub`. Set `HF_HOME` consistently to relocate it. Model loading uses local files only. CPU PyTorch and the Python packages require additional disk space.
- Optional `qwen2.5:0.5b` is an Ollama tag (roughly 400 MB). Its local digest depends on the pull. Record `ollama list` when reporting a generation run. The usual Windows cache is `$HOME\.ollama\models`. After pulling, local generation can run offline.

### API and tests

[Interactive API contracts](http://127.0.0.1:8104/docs) expose GET /health, POST /search, POST /answer and GET /source/{snapshot}/{name}. The source route serves the indexed original, with a browser page fragment for PDF links.

```powershell
Invoke-RestMethod http://127.0.0.1:8104/health
$body = @{question='What is the hotel cap?'; as_of='2025-07-31'; region='India'; mode='bm25'; answer_mode='extractive'} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8104/answer -Method Post -ContentType application/json -Body $body
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q -m models
.\.venv\Scripts\python.exe -m benchmark.demo_smoke
```

The last command needs both running services and the dense index. For a lightweight benchmark use `python -m benchmark.run --modes bm25 --out reports-bm25` with the project interpreter.

### Evaluation protocol and design decision

Gold labels associate **date + versioned source section + required fact**. They are outside the retrieval package and were authored from the fixtures. The development split contains 20 questions including the public demo. The held-out split contains 26. Paraphrases of a task and related variants stay together. New domains and employee near-matches in held-out exercise transfer. Both sets share the small synthetic corpus and author, so these scores cannot estimate performance on real employee traffic.

Recall@5 is the mean fraction of required dated clauses found per answerable query. MRR@5 is the reciprocal rank of the first required dated clause, averaged across answerable queries. Comparison completeness separately requires both dated clauses. The evaluation checks every hit's permitted period, historical citations against the labelled version/date, refusal counts, required fact strings on the corresponding dated answer lines, and exact citation-to-source excerpt equality. Support additionally requires the expected source identity and required fact in that source. This deterministic proxy covers these labels. It cannot establish arbitrary textual entailment. Per-query output records each ranked list, selection, timing sample and candidate count. All four methods use the same snapshot and labels, one warm-up per mode, three measured searches per query, and the same final five-hit budget. First model load is reported separately from warm search.

**Decision.** Dense alone was the strongest held-out baseline (Recall@5 and MRR@5 both 1.000). Reranking reached MRR@5 0.975 at a higher CPU cost and yielded the same 14/20 supported answers. Keep BM25 as the zero-download demo and prefer dense for this benchmark once the encoder is available.

### Dense evidence check: development tuning and full rerun

The four requested paraphrases were previously published failure cases. Their policy clauses supplied the vocabulary for this revision: PO/purchase order, supper/evening meal, bid/quote and ill/sick. The evidence check also recognizes solicit/obtain. A weak dense match now has an additional route when the top passage contains two distinct matching terms in one rule sentence, including a recognized synonym. The expense-item check runs first. Retrieval, the 0.45 cosine threshold, generation prompt and frozen labels stayed fixed.

**Development protocol.** Tuning used development examples only. An invoice probe tested “solicit” against “obtain,” with controls for a missing invoice, a modal verb as the only second match, terms split across sentences, and a lower-ranked candidate. Vocabulary tests distinguish supper from breakfast. The frozen rule retained all 16 supported development answers and all four development abstentions. The four requested cases and the two parking cases were checked after freezing. They measure regressions on previously known failures; an independent estimate of generalization needs fresh queries.

**Full dense rerun.** All 46 ranked lists matched commit `4be4506`. The four requested paraphrases were the only answer texts that changed in either mode. Each now returned the applicable fact from the correct version 1 clause. [Dense retrieval report](reports/dense/summary.md) · [Paired answers and source excerpts](reports/dense-generation.json)

- **Caregiver leave (Q26).** LEV-GL-017 §C1 grants **3 paid days per year** to care for a sick dependent.
- **PO (Q28).** PRC-GL-003 §P1 requires a purchase order **before committing more than USD 500** to a supplier.
- **Procurement bids (Q30).** PRC-GL-003 §P2 requires **3 written quotes for procurement above USD 5,000**. Both answers retained the threshold.
- **UK supper (Q36).** EXP-UK-005 §F1 sets **GBP 28 per traveller**. The extractive answer also quoted the alcohol exclusion. In the previous run Ollama gave the amount and omitted that qualification; the current renderer includes it as a labelled quotation.

Both modes declined **10/10 unanswerable queries**, including hotel parking and valet parking (Q43 and Q44), with zero citations and no generation call for either parking question. Incorrect declines fell from **4/36 to 0/36**. Supported answers rose from **32/36 to 36/36** extractive and from **31/36 to 35/36** Ollama. On the held-out split, extractive scored **20/20** and Ollama **19/20**. All **40/40** citations resolved in each mode. Ollama made 36 CPU calls with zero fallbacks; generation and validation took **649.9 ms p50** and **1,768.3 ms p95** across calls. These are single-pass timings.

**Trade-offs.** Sentence-level corroboration can recover an entitlement whose heading has no words in common with the question. Requiring two terms in one sentence limits matches from unrelated sentences but can miss rules split across sentences. Co-occurrence also cannot establish the direction of a rule, an exception or the meaning of an acronym outside this corpus. The tiny glossary and the frozen fact-string checks target this synthetic policy collection.

### Condition retention in Ollama answers

The 4 December 2026 dense rerun compared the 46 responses against commit `a1a5cad`. All ranked lists and extractive answer texts matched. Only development queries were used to choose the prompt and rendering approach. On development, requiring the small model to reproduce every marked sentence itself triggered 4 extractive fallbacks in one trial and 12 in a structured-output trial. The chosen approach produced 16 genuine model responses, four expected abstentions and zero fallbacks. The prompt and source-quotation rule were frozen before the held-out evaluation.

**What changed for users.** On Q34 the model answered that contractors cannot claim a cash monitor allowance. The same dated citation now adds the source sentence requiring **sponsor approval before borrowing an external monitor** (REM-GL-012 v1, §W1). On Q36 the model gave **GBP 28 per traveller** and the source quotation adds **“Alcohol is excluded.”** (EXP-UK-005 v1, §F1).

**Measured results.** A separate condition rubric checks all required phrases on the answer line tied to the expected dated clause. It covers seven versioned clauses and 18 dated clause occurrences, including both legs of comparisons. Scoring the previous Ollama answers gave **9/18** complete condition sets. The new model text alone achieved **10/18**; the delivered answers with labelled source wording achieved **18/18** (development 12/12, held-out 6/6). Eight answers received quotations. The original fact-and-citation metric rose from **35/36 to 36/36** for Ollama, matching extractive. Both modes declined **10/10** unanswerable questions, including both parking questions. All **40/40** citations resolved. Across 36 actual Ollama calls with zero fallbacks, generation and validation took **860.2 ms p50** and **1,768.7 ms p95**. [Per-query results and timings](reports/dense-generation.json) · [Condition scoring rubric](benchmark/conditions.json)

**Trade-offs.** The quoted sentences come from the cited version and retain its precise wording. An accurate paraphrase can still receive a redundant quotation because the runtime checks wording rather than semantic equivalence. A condition expressed without a recognized marker may be missed, and supplementing a claim cannot correct a contradictory model statement. The phrase-based rubric measures selected conditions rather than complete legal or semantic correctness.

With the dense index built and the local Ollama model pulled, reproduce both dense runs from the repository root:

```powershell
.\.venv\Scripts\python.exe -m benchmark.run --modes dense --out reports/dense
.\.venv\Scripts\python.exe -m benchmark.compare_answers
```

The paraphrase revision includes a real dense regression check for the four recovered clauses and the two parking abstentions.

### Verification record

The reference run used Windows and Python 3.11.13 with CPU models. All 23 fast tests passed. One dedicated integration test exercised real dense, hybrid and cross-encoder inference and passed. The Streamlit AppTest smoke exercised the four acceptance questions and rendered ten passages across a real HTTP BM25/dense comparison. The source endpoint returned the indexed PDF bytes and both original PDF pages were visually inspected. Tests use a simulated encoder interruption, unavailable generator and invented citation for failure injection. No simulated scores appear in the benchmark. The real Ollama smoke passed on the installed Windows service on 3 December 2026.

**Four-question Ollama demo.** On 3 December 2026, all four published questions passed through the FastAPI answer route with BM25 retrieval and Ollama selected. The Windows service ran Ollama 0.40.19 and `qwen2.5:0.5b` on CPU (model digest `a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67`). The three hotel answers reported `answer_mode=ollama` and no fallback warning.

- **A · 15 July booking.** INR 4,000 per night. E1 cited TRV-IN-014 v1, §H2. Generation took 2,355 ms.
- **B · 15 August booking, paraphrased.** INR 5,000 per night. E1 cited TRV-IN-014 v2, §H2, PDF page 1. Generation took 906 ms.
- **C · Compare July and August.** The generated July line paired 2025-07-15 and INR 4,000 per night with E1. The August line paired 2025-08-15 and INR 5,000 per night with E2. The test opened both snapshot-specific source links and matched each cited excerpt to its own H2 clause. Generation took 1,942 ms. [E1 · July Markdown](demo/TRV-IN-014-v1.md) · [E2 · August PDF, page 1](demo/TRV-IN-014-v2.pdf#page=1)
- **D · Pet-sitting.** The response was “2025-12-31: insufficient supporting evidence in the selected scope.” The evidence gate returned zero citations and made no model call (0 ms generation). It made no determination about eligibility for reimbursement.

The live suite reported **4 passed in 6.43 s**. Each generation time above is one client-side observation covering the local model request and validation. In the earlier August-only run, the first request after restarting the service took 3,498 ms and its immediate repeat took 651 ms. Reproduce the four cases with `.\.venv\Scripts\python.exe -m pytest -q -s -m generation`.

During setup the automatic GPU path returned an incomplete JSON response on this machine. PolicyLens now requests CPU inference and checks Ollama's completion flag. An early CPU run echoed the question with a valid evidence ID. A shorter prompt with the dated excerpt and an explicit claim format produced the verified answer. The four live cases exercise the public demo. The paired benchmark above extends this check to all 46 questions with dense retrieval.

