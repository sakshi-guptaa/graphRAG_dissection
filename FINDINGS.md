# GraphRAG Dissection — Findings

Systematic A/B comparison of plain RAG vs GraphRAG variants on the MultiHop-RAG
news corpus. Each phase changes exactly one variable; the same 20-question golden
set (`eval/golden_set.json`) is used throughout for reproducible cross-phase comparison.

**Golden set:** 20 questions — 5 × inference, 5 × comparison, 5 × temporal, 5 × null.
**Metrics:** Recall@8, MRR (retrieval) · Accuracy via LLM judge (generation).
**Headline question:** Does GraphRAG beat the best-known plain RAG on comparison/temporal?

---

## Master Scorecard

| Phase | Key change | plain acc | plain R@8 | local acc | local R@8 | global acc |
|---|---|---|---|---|---|---|
| 0-baseline | — | 0.850 | 0.933 | 0.550 | 0.000 | 0.650 |
| 1-best-plain-rag | hybrid RRF + HyDE | | = | = | = | = |
| 2-community-level | community level sweep | = | = | | | |
| 3-drift-search | DRIFT route wired | = | = | | | |
| 4-entity-types | entity type config | = | = | | | |
| 5-chunk-size | chunk size sweep | | | | | |

Legend: `=` unchanged from previous phase · blank = TBD · `+X` / `-X` = delta from previous

---

## Phase 0 — Baseline

**Branch:** `phase/0-baseline`
**What changed:** Nothing. Vanilla pipeline: cosine top-8 / community_level=2.

### Config
| Component | Setting |
|---|---|
| Plain RAG retrieval | cosine top-8 (no hybrid, no HyDE) |
| GraphRAG community_level | 2 |
| Embedding model | text-embedding-3-small (both pipelines) |
| Chat model | gpt-4o-mini (extraction + generation + judge) |
| Chunk size | 1200 tokens, 100 overlap |

### Results

**plain RAG**

| question_type | n | recall@8 | mrr | accuracy |
|---|---|---|---|---|
| inference | 5 | 0.900 | 0.767 | 1.000 |
| comparison | 5 | 1.000 | 1.000 | 0.800 |
| temporal | 5 | 0.900 | 0.633 | 0.600 |
| null | 5 | n/a | 0.000 | 1.000 |
| ALL | 20 | 0.933 | 0.600 | 0.850 |

**graphrag_local**

| question_type | n | recall@8 | mrr | accuracy |
|---|---|---|---|---|
| inference | 5 | 0.000 | 0.000 | 0.800 |
| comparison | 5 | 0.000 | 0.000 | 0.600 |
| temporal | 5 | 0.000 | 0.000 | 0.400 |
| null | 5 | n/a | 0.000 | 0.400 |
| ALL | 20 | 0.000 | 0.000 | 0.550 |

**graphrag_global**

| question_type | n | accuracy |
|---|---|---|
| inference | 5 | 0.800 |
| comparison | 5 | 0.600 |
| temporal | 5 | 0.600 |
| null | 5 | 0.600 |
| ALL | 20 | 0.650 |

### Analysis

Plain RAG wins overall accuracy (0.850) by a significant margin vs graphrag_global (0.650) and
graphrag_local (0.550). The R@8 / MRR numbers for both GraphRAG routes are 0.000 — this is
expected: GraphRAG does not return source chunk doc-ids in the same format as Chroma, so retrieval
metrics are not meaningful for those routes (the eval runner can only track chunks from plain RAG's
Chroma index).

Key per-type findings:
- **Null queries**: Plain RAG perfectly abstains (1.000); GraphRAG global hallucinates on 2/5 (0.600);
  GraphRAG local hallucinates on 3/5 (0.400). GraphRAG's community summaries introduce confident
  but wrong answers when the question has no answer in the corpus.
- **Inference**: All routes competent (plain 1.000, global 0.800, local 0.800). Plain RAG's dense
  cosine retrieval lands the right chunk directly.
- **Comparison**: Plain RAG 0.800, both GraphRAG 0.600. The one shared miss (Q6) tripped all three.
- **Temporal**: The weakest category for everyone (plain 0.600, global 0.600, local 0.400). Two
  questions (Q13, Q14) required cross-article date reasoning that stumped all routes.

### Conclusion

Vanilla plain RAG (cosine top-8) outperforms both GraphRAG routes on this 20-question golden set
at baseline. GraphRAG's community-based summarization hurts on null and temporal queries where the
community reports confidently synthesize information that isn't actually there or lose the precise
date-ordering detail. Phase 1 will add hybrid RRF + HyDE to plain RAG to lock in its best possible
config before the GraphRAG knobs are tuned.

---

## Phase 1 — Best Plain RAG

**Branch:** `phase/1-best-plain-rag`
**What changed:** Plain RAG retrieval upgraded with rag-dissection's winning techniques.
GraphRAG side unchanged.

- **Hybrid BM25 + dense RRF** (α=0.7, k=60, top-20 candidates each side) — rag-dissection Phase 5 winner
- **HyDE** (generate hypothetical news excerpt before embedding query) — rag-dissection Phase 6 winner
- No reranking (rag-dissection Phase 4 dropped — hurt all metrics)

*(results TBD)*

---

## Phase 2 — Community Level Sweep

**Branch:** `phase/2-community-level`
**What changed:** `COMMUNITY_LEVEL` in `graphrag_app/query.py` swept across 0, 1, 2, 3.
Plain RAG unchanged.

*(results TBD)*

---

## Phase 3 — DRIFT Search

**Branch:** `phase/3-drift-search`
**What changed:** DRIFT search wired as a 4th route. Tests the hybrid middle ground
between local (1-hop entity expansion) and global (map-reduce summaries).

*(results TBD)*

---

## Phase 4 — Entity Types

**Branch:** `phase/4-entity-types`
**What changed:** `entity_types` in `settings.yaml` swept across 3 configs (4-type,
7-type current, 9-type extended). Re-index required.

*(results TBD)*

---

## Phase 5 — Chunk Size

**Branch:** `phase/5-chunk-size`
**What changed:** Token chunk size swept across 600, 1200 (current), 2000. Both plain
RAG and GraphRAG re-indexed to keep comparison fair.

*(results TBD)*
