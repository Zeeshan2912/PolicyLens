# PolicyLens synthetic retrieval benchmark

Snapshot `a4e269562fbd2774eea31970625c78089d30eee81bf3cb3fb86a1aa548a202d0`. 15 documents, 30 clauses. Python 3.11.13 on Windows-10-10.0.26300-SP0, AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD, 12 logical CPUs.
Warm search wall time includes SQLite snapshot read, query encoding, filtering and ranking. 3 repeats/query. Model loads below include first imports where applicable. Two PyTorch CPU threads. Extractive answers only.
Model revisions: {'dense': ('sentence-transformers/all-MiniLM-L6-v2', '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'), 'rerank': ('cross-encoder/ms-marco-MiniLM-L-6-v2', '233902d25c440f23af6f7d6e94d2946bac0bee0a')}.


## bm25

**dev** (16 answerable, 4 unanswerable)

- Recall@5 1.000, MRR@5 0.839, all required comparison clauses 2/2.
- Eligible ranked results on 20/20 queries. Correct dated citations in historical/comparison answers 4/4.
- Declined unanswerable 4/4. Fully declined answerable 0/16. Partial 0/16.
- Required facts in dated answer text 16/16. Exact gold source and supporting facts 16/16. Resolvable citation IDs 18/18.
- Warm search p50 3.56 ms, p95 3.97 ms.

**held** (20 answerable, 6 unanswerable)

- Recall@5 0.950, MRR@5 0.875, all required comparison clauses 2/2.
- Eligible ranked results on 26/26 queries. Correct dated citations in historical/comparison answers 4/4.
- Declined unanswerable 4/6. Fully declined answerable 6/20. Partial 0/20.
- Required facts in dated answer text 14/20. Exact gold source and supporting facts 14/20. Resolvable citation IDs 18/18.
- Warm search p50 3.52 ms, p95 3.97 ms.

Observed mismatch Q26 (My dependent is ill. How long can I take off?): gold [{'id': 'LEV-GL-017@1/C1', 'date': '2025-12-31', 'fact': '3 paid days'}], retrieved [('2025-12-31', 'LEV-GL-017@1/C1'), ('2025-12-31', 'REM-GL-011@1/W1')], selected [].
- dense first load: 11.47 s

## dense

**dev** (16 answerable, 4 unanswerable)

- Recall@5 1.000, MRR@5 1.000, all required comparison clauses 2/2.
- Eligible ranked results on 20/20 queries. Correct dated citations in historical/comparison answers 4/4.
- Declined unanswerable 4/4. Fully declined answerable 0/16. Partial 0/16.
- Required facts in dated answer text 16/16. Exact gold source and supporting facts 16/16. Resolvable citation IDs 18/18.
- Warm search p50 15.32 ms, p95 17.11 ms.

**held** (20 answerable, 6 unanswerable)

- Recall@5 1.000, MRR@5 1.000, all required comparison clauses 2/2.
- Eligible ranked results on 26/26 queries. Correct dated citations in historical/comparison answers 4/4.
- Declined unanswerable 4/6. Fully declined answerable 6/20. Partial 0/20.
- Required facts in dated answer text 14/20. Exact gold source and supporting facts 14/20. Resolvable citation IDs 18/18.
- Warm search p50 15.62 ms, p95 21.30 ms.

Observed mismatch Q26 (My dependent is ill. How long can I take off?): gold [{'id': 'LEV-GL-017@1/C1', 'date': '2025-12-31', 'fact': '3 paid days'}], retrieved [('2025-12-31', 'LEV-GL-017@1/C1'), ('2025-12-31', 'LEV-GL-002@2/L2')], selected [].

## hybrid

**dev** (16 answerable, 4 unanswerable)

- Recall@5 1.000, MRR@5 0.969, all required comparison clauses 2/2.
- Eligible ranked results on 20/20 queries. Correct dated citations in historical/comparison answers 4/4.
- Declined unanswerable 4/4. Fully declined answerable 0/16. Partial 0/16.
- Required facts in dated answer text 16/16. Exact gold source and supporting facts 16/16. Resolvable citation IDs 18/18.
- Warm search p50 16.59 ms, p95 20.27 ms.

**held** (20 answerable, 6 unanswerable)

- Recall@5 1.000, MRR@5 0.938, all required comparison clauses 2/2.
- Eligible ranked results on 26/26 queries. Correct dated citations in historical/comparison answers 4/4.
- Declined unanswerable 4/6. Fully declined answerable 6/20. Partial 0/20.
- Required facts in dated answer text 14/20. Exact gold source and supporting facts 14/20. Resolvable citation IDs 18/18.
- Warm search p50 15.91 ms, p95 18.99 ms.

Observed mismatch Q26 (My dependent is ill. How long can I take off?): gold [{'id': 'LEV-GL-017@1/C1', 'date': '2025-12-31', 'fact': '3 paid days'}], retrieved [('2025-12-31', 'LEV-GL-017@1/C1'), ('2025-12-31', 'EXP-IN-008@1/M2')], selected [].
- rerank first load: 0.07 s

## rerank

**dev** (16 answerable, 4 unanswerable)

- Recall@5 1.000, MRR@5 1.000, all required comparison clauses 2/2.
- Eligible ranked results on 20/20 queries. Correct dated citations in historical/comparison answers 4/4.
- Declined unanswerable 4/4. Fully declined answerable 0/16. Partial 0/16.
- Required facts in dated answer text 16/16. Exact gold source and supporting facts 16/16. Resolvable citation IDs 18/18.
- Warm search p50 154.86 ms, p95 337.81 ms.

**held** (20 answerable, 6 unanswerable)

- Recall@5 1.000, MRR@5 0.975, all required comparison clauses 2/2.
- Eligible ranked results on 26/26 queries. Correct dated citations in historical/comparison answers 4/4.
- Declined unanswerable 4/6. Fully declined answerable 6/20. Partial 0/20.
- Required facts in dated answer text 14/20. Exact gold source and supporting facts 14/20. Resolvable citation IDs 18/18.
- Warm search p50 162.34 ms, p95 301.60 ms.

Observed mismatch Q26 (My dependent is ill. How long can I take off?): gold [{'id': 'LEV-GL-017@1/C1', 'date': '2025-12-31', 'fact': '3 paid days'}], retrieved [('2025-12-31', 'LEV-GL-017@1/C1'), ('2025-12-31', 'LEV-GL-002@2/L2')], selected [].

Installed versions: {'numpy': '2.3.2', 'pydantic': '2.11.7', 'pypdf': '5.4.0', 'fastapi': '0.116.1', 'streamlit': '1.48.0', 'torch': '2.8.0', 'sentence-transformers': '5.1.0', 'transformers': '4.55.0'}
