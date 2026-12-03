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

Extractive mode quotes the first sufficient top-five clause per requested date. For supported expense phrasings such as “expense X at Y” and “does Y include X?”, the gate isolates the requested item, strips generic cost words, and requires its normalized head word in the clause heading or excerpt. This prevents the location alone from justifying an answer. BM25 then uses the existing heading-overlap rule. Modes with embeddings can also accept the first dense hit in that date's eligible pool when its raw cosine is at least **0.45**. Fusion and cross-encoder scores use different scales; neither is used as a cosine. The gate reuses the vector score computed during retrieval.

On Windows, install Ollama with `winget install --id Ollama.Ollama --exact` and open a new PowerShell in the repository root. If the local service is stopped, run `ollama serve` in another terminal. Pull the model once, then run the live test with output enabled to see each dated answer or abstention and its generation time.

```powershell
ollama pull qwen2.5:0.5b
.\.venv\Scripts\python.exe -m pytest -q -s -m generation
```

Select **ollama** in the UI. Generation sends the question and selected dated excerpts with request-local evidence IDs to the fixed loopback chat endpoint. No tools are exposed. The response schema requires one claim per supplied ID. Unknown, missing or repeated IDs and new numeric literals trigger a labelled extractive fallback. A missing model, refused connection, invalid JSON or 45-second timeout also yields a warning and generation timing. Valid identifiers and numbers alone cannot prove semantic support. The retrieval benchmark uses extractive answers. The paired dense benchmark below evaluates both answer modes on all 46 questions.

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

The original gate accepted hotel clauses for two parking questions and declined supported questions with little heading overlap. These failures were already public. For this revision, tuning used the **20 development queries** and four additional development probes from the same hotel, expense and vendor domains. The frozen 46-query labels, retrieval parameters and generation prompt stayed fixed. Known held-out failures are regression checks; this rerun is not an independent test on unseen traffic.

**Calibration.** The first dense hit scored about 0.48 or higher for the answerable development cases and at most 0.31 for the four unanswerable cases. A proof-of-purchase paraphrase scored 0.55 and a first-bill supplier paraphrase scored 0.49. A 0.45 cutoff admitted both. A separate probe about laundry at a hotel scored 0.46 against the hotel cap, demonstrating why cosine alone was insufficient. Both laundry and dry-cleaning probes were declined after checking the expense itself. The original development set retained 16/16 supported answers and 4/4 correct abstentions. The threshold and expense rule were frozen before running held-out evaluation.

**Full dense rerun.** Both answer modes used identical top-five evidence for each query. All 46 ranked lists matched the preceding run at commit `79127b2`. Held-out Recall@5 and MRR@5 remained 1.000. [Current dense retrieval report](reports/dense/summary.md) · [Paired answers, citations and timings](reports/dense-generation.json)

- **False answers and false declines.** Both modes declined **10/10** unanswerable queries, up from **8/10**. Q43 (hotel parking) and Q44 (valet parking) both returned insufficient evidence, zero citations and no model call. Incorrect declines fell from **6/36 to 5/36** answerable queries. Q40, “How long do we keep access logs?”, now returns **90 days** from SEC-GL-015 v1, §S2.
- **Answer quality and support.** The number of answerable queries with all required facts and dated sources rose from **30 to 31/36** extractive and from **29 to 30/36** Ollama. On held-out alone, the counts rose from 14 to **15/20** and from 13 to **14/20**, respectively. Both modes resolved **35/35** emitted citations and retained both facts on all four two-date comparisons.
- **Generation cost.** Ollama 0.40.19 ran `qwen2.5:0.5b` on CPU. It made **31** calls with zero fallbacks, down from 32 calls. Across those calls, generation and validation took **661.8 ms p50** and **1,946.3 ms p95**. Including the 15 skipped calls gives **585.6 ms** and **1,682.7 ms** across all 46 requests. Extractive generation was 0 ms. These are single-pass observations.
- **Trade-offs.** An explicit expense check can reject a valid synonym: the source says “monitor” while Q32 asks about an “external display.” Conversely, outside the expense patterns a high cosine can still accept a topically similar passage that omits the requested rule. Q26 (caregiver leave), Q28 (PO), Q30 (bids), Q32 (display) and Q36 (supper) still abstain. The small development set does not establish a generally safe cosine threshold.

**What changed in the answers?** On Q34, the contractor monitor question, Ollama returned “Contractor monitor allowance is unavailable.” The cited clause says that the *cash* allowance is unavailable and that borrowing a monitor requires sponsor approval. Extractive mode retained both details. The frozen label requires “sponsor approval,” so Ollama lost one point despite retrieving and citing the correct clause. Q29 illustrates a limit of that score: Ollama preserved “3 written quotes” and earned credit while omitting the source’s “above USD 5,000” condition.

With the dense index built and the local Ollama model pulled, reproduce both dense runs from the repository root:

```powershell
.\.venv\Scripts\python.exe -m benchmark.run --modes dense --out reports/dense
.\.venv\Scripts\python.exe -m benchmark.compare_answers
```

The gate revision passed 24 fast tests, five real retrieval-model checks and all four live Ollama demo tests.

### Verification record

The reference run used Windows and Python 3.11.13 with CPU models. All 23 fast tests passed. One dedicated integration test exercised real dense, hybrid and cross-encoder inference and passed. The Streamlit AppTest smoke exercised the four acceptance questions and rendered ten passages across a real HTTP BM25/dense comparison. The source endpoint returned the indexed PDF bytes and both original PDF pages were visually inspected. Tests use a simulated encoder interruption, unavailable generator and invented citation for failure injection. No simulated scores appear in the benchmark. The real Ollama smoke passed on the installed Windows service on 3 December 2026.

**Four-question Ollama demo.** On 3 December 2026, all four published questions passed through the FastAPI answer route with BM25 retrieval and Ollama selected. The Windows service ran Ollama 0.40.19 and `qwen2.5:0.5b` on CPU (model digest `a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67`). The three hotel answers reported `answer_mode=ollama` and no fallback warning.

- **A · 15 July booking.** INR 4,000 per night. E1 cited TRV-IN-014 v1, §H2. Generation took 2,355 ms.
- **B · 15 August booking, paraphrased.** INR 5,000 per night. E1 cited TRV-IN-014 v2, §H2, PDF page 1. Generation took 906 ms.
- **C · Compare July and August.** The generated July line paired 2025-07-15 and INR 4,000 per night with E1. The August line paired 2025-08-15 and INR 5,000 per night with E2. The test opened both snapshot-specific source links and matched each cited excerpt to its own H2 clause. Generation took 1,942 ms. [E1 · July Markdown](demo/TRV-IN-014-v1.md) · [E2 · August PDF, page 1](demo/TRV-IN-014-v2.pdf#page=1)
- **D · Pet-sitting.** The response was “2025-12-31: insufficient supporting evidence in the selected scope.” The evidence gate returned zero citations and made no model call (0 ms generation). It made no determination about eligibility for reimbursement.

The live suite reported **4 passed in 6.43 s**. Each generation time above is one client-side observation covering the local model request and validation. In the earlier August-only run, the first request after restarting the service took 3,498 ms and its immediate repeat took 651 ms. Reproduce the four cases with `.\.venv\Scripts\python.exe -m pytest -q -s -m generation`.

During setup the automatic GPU path returned an incomplete JSON response on this machine. PolicyLens now requests CPU inference and checks Ollama's completion flag. An early CPU run echoed the question with a valid evidence ID. A shorter prompt with the dated excerpt and an explicit claim format produced the verified answer. The four live cases exercise the public demo. The paired benchmark above extends this check to all 46 questions with dense retrieval.

