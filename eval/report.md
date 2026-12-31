# FilingLens eval

Answering model: `gemini-3.1-flash-lite` · judge: `gemini-3-flash-preview` · embeddings `BAAI/bge-small-en-v1.5` · 30 questions: 9 factual, 4 reasoning, 5 cross_doc, 2 flag, 10 unanswerable

Two runs, never mixed in one row: the headline is from **31 December 2026**, with the word-by-word verifier; the retrieval ablation and the rows marked 18 Nov 2026 are from the earlier report, with the previous verifier.

## Headline (hybrid+rerank, verifier on) — run of 31 December 2026

| Metric | Value |
|---|---|
| Answer accuracy (20 answerable) | 90% (18/20) |
| · factual | 89% (8/9) |
| · reasoning | 3/4 |
| · cross_doc | 100% (5/5) |
| · flag | 2/2 |
| Citation precision (verified citations on a gold page) | 100% (29/29) |
| Citation precision if unverified citations were shown | 100% (30/30) |
| Model citations rejected by the verifier | 3% (1/30) |
| Correct abstention (10 unanswerable) | 100% (10/10) |
| · of which by the period guard (rule, not the model) | 1 |
| False abstention on answerable | 5% (1/20) |
| Answers with no verified citation | 0% (0/20) |
| Median latency (grading ran alongside) | 9.5s |

The two answers marked wrong:

- **v01**, Vodafone Idea's Q2 FY27 revenue: the answer gave the correct figure (Rs. 11,884 Cr). Its only citation joined two separate parts of page 5 with "...", so the verifier rejected it and the answer was labelled "Unverified"; this is also the one false abstention. The judge marked it wrong because it left out the 6.2% YoY and 1.7% QoQ growth in the gold answer.
- **y05**, why YES Bank's net interest margin fell in Q2 FY27: the answer gave the correct cause (FCNR deposits). The judge marked it wrong because it left out the size of the fall in the gold answer (about 12-14 bps).

The previous verifier, run on the same answers, rejects the same one citation.

## Retrieval ablation — gold page in the 8 excerpts the LLM sees (hit@8 / MRR) — 18 November 2026

| Config | all | factual | reasoning | cross_doc | flag | cross_doc: all docs |
|---|---|---|---|---|---|---|
| bm25 | 90% (18/20) / 0.75 | 89% (8/9) / 0.74 | 4/4 / 0.79 | 80% (4/5) / 0.65 | 2/2 / 1.00 | 60% (3/5) |
| vector | 85% (17/20) / 0.64 | 89% (8/9) / 0.63 | 3/4 / 0.62 | 80% (4/5) / 0.51 | 2/2 / 1.00 | 40% (2/5) |
| hybrid | 100% (20/20) / 0.82 | 100% (9/9) / 0.84 | 4/4 / 0.80 | 100% (5/5) / 0.75 | 2/2 / 1.00 | 100% (5/5) |
| hybrid+rerank | 100% (20/20) / 0.85 | 100% (9/9) / 0.89 | 4/4 / 0.49 | 100% (5/5) / 1.00 | 2/2 / 1.00 | 100% (5/5) |

## End-to-end by config

| Config | Run | Prompt | Model | Accuracy | Reasoning acc. | Citation precision | Verifier rejected | Abstention | False abstention |
|---|---|---|---|---|---|---|---|---|---|
| hybrid+rerank | 31 Dec 2026 | v1 | gemini-3.1-flash-lite | 90% (18/20) | 3/4 | 100% (29/29) | 3% (1/30) | 100% (10/10) | 5% (1/20) |
| hybrid+rerank (earlier run) | 18 Nov 2026 | v1 | gemini-3.1-flash-lite | 100% (20/20) | 4/4 | 100% (30/30) | 0% (0/30) | 100% (10/10) | 0% (0/20) |
| hybrid+rerank@3.5lite | 18 Nov 2026 | v1 | gemini-3.5-flash-lite | 80% (16/20) | 3/4 | 100% (23/23) | 0% (0/23) | 100% (10/10) | 10% (2/20) |
| hybrid@3.5lite | 18 Nov 2026 | v1 | gemini-3.5-flash-lite | 80% (16/20) | 2/4 | 100% (25/25) | 4% (1/26) | 100% (10/10) | 10% (2/20) |
