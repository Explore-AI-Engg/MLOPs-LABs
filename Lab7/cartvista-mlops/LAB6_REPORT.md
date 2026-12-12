# Lab 6 Report: CartVista Support RAG with Evaluation-Driven Development

## 1. Goal in one paragraph

Build a support chatbot that answers customer questions **only from CartVista's policy documents** (RAG: Retrieval-Augmented Generation), then **measure** how good it is with a repeatable test harness, and **track** every experiment in MLflow. The lesson: *do not trust a few hand-tried questions; trust numbers from a golden set.*

---

## 2. Big picture

```
                         ┌───────────────────────── BUILD ─────────────────────────┐
 kb/*.md  ─▶ CHUNK ─▶ EMBED ─▶ INDEX (Qdrant)                                       │
 (policies)  split    vectors    store                                              │
                                   │                                                │
 Question ─▶ EMBED ─▶ RETRIEVE top-k ─▶ PROMPT (context+rules) ─▶ LLM ─▶ Answer [source]
                                                                                    │
                         └───────────────────────── MEASURE ───────────────────────┘
 GOLDEN SET (12 Q) ─▶ run pipeline ─▶ R / A / F / C scores ─▶ MLflow (compare runs)
```

| Folder / file | Role |
|---|---|
| `kb/*.md` | Knowledge base: cancellations, delivery, membership, payments, refunds |
| `rag_pipeline.py` | The RAG system (chunk, embed, index, retrieve, generate) |
| `golden_set.py` | 12 test questions with expected source file and must-have keywords |
| `evaluate_rag.py` | The test harness that scores the pipeline and logs to MLflow |
| `judge_test.py` | Stress test for the LLM judge (exercise E2) |
| `mlflow.db`, `qdrant_local/` | Experiment history and the local vector database |

---

## 3. Stage-by-stage components

### Stage 1: Chunking (`chunk_docs`)

**What:** split each document into overlapping windows of words.

```
 words: w1 w2 w3 ... w60 | w46 ... w105 | w91 ...
        └── chunk 1 ───┘   └─ chunk 2 ─┘
                 overlap = 15 words repeated
                 step = chunk_size - overlap
```

**Why:** an embedding of a whole book blurs everything; an embedding of one sentence loses context. Chunks make each vector represent one focused idea. Overlap stops a fact from being cut in half at a boundary.

**When to tune:** chunk size is a *hyperparameter*. Too small leaves fragments; too large adds noise for the model. Our results: 60 was best, 200 was worst.

### Stage 2: Embedding (`SentenceTransformer all-MiniLM-L6-v2`)

**What:** converts text into a 384-number vector. Similar meaning gives nearby vectors.

**Why:** keyword search misses paraphrases ("spoiled milk" vs "perishable groceries"). Vectors compare *meaning*.

**Rule:** index and query must use the **same** embedder, or distances are meaningless.

### Stage 3: Indexing (`build_index`, Qdrant)

**What:** stores each vector plus a payload (`text`, `source`) in the collection `cartvista_kb`, using cosine distance. It runs locally with no server (`QdrantClient(path=...)`).

**Why:** a vector database finds the nearest vectors fast and keeps the source file attached for citations.

**Fix we made:** `recreate_collection` is deprecated, so we now delete and create the collection.

### Stage 4: Retrieval (`retrieve`)

**What:** embeds the question and returns the `top_k` closest chunks with scores.

**Fix we made:** newer qdrant-client removed `search`, so the code uses `query_points(...).points`.

**top-k trade-off:** too low misses facts. Too high adds noise and tokens.

| top-k | Retrieval | Answers | Cost (tokens) |
|---|---|---|---|
| 1 | 8/12 | 8/12 | lowest |
| **3** | **12/12** | **12/12** | **moderate** (chosen) |
| 5 | 12/12 | 12/12 | highest, no gain |

(Chunk 60. Our KB is tiny, so top-5 is effectively the entire KB.)

### Stage 5: Generation (`answer`, Ollama `llama3.2:3b`)

**What:** builds a prompt that says "answer ONLY from the context; otherwise say I don't have that information; end with `[source.md]`", sends it to the local LLM, and returns the answer and the hits.

**Why a strict prompt:** it limits hallucination and gives the out-of-scope behaviour we test ("Do you sell mobile phones?").

**Fix we made:** the model `llama3.2:1b` wasn't installed, so we use `llama3.2:3b`.

### Stage 6: Experiment tracking (MLflow)

**What:** every run logs parameters (chunk size, overlap, top-k, model) and metrics.

**Why:** you can compare configurations side by side instead of remembering them.

```
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Run it from the project folder so it reads the same `mlflow.db`.

### Stage 7: The golden set

**What:** 12 questions, each with the expected source file and keywords the answer must contain. One is out of scope, as a safety probe.

**Why:** a fixed test set makes experiments comparable and catches regressions.

### Stage 8: The evaluation harness (`evaluate_rag.py`)

For each golden question the harness runs `answer()` and computes four signals:

```
 ┌────┬─────────────────────┬──────────────────────────────────────────┐
 │ R  │ Retrieval hit       │ expected file among retrieved files?     │
 │ A  │ Answer correct      │ must-have keyword appears in answer?     │
 │ F  │ Faithful            │ LLM judge: no claim beyond the context?  │
 │ C  │ Cited               │ answer cites a retrieved [file]?         │
 └────┴─────────────────────┴──────────────────────────────────────────┘
```

Usage:
```
python evaluate_rag.py --chunk-size 60 --overlap 15 --top-k 3
```
Why four signals: they separate *where* a failure happens, which is retrieval, generation, or judging.

---

## 4. The exercises and what we learned

### B3: Compare chunk sizes (anecdote vs harness)

| Chunk | Retrieval | Answers |
|---|---|---|
| 20 | 12/12 | 11–12/12 |
| 60 | 12/12 | 12/12 |
| 200 | 12/12 | 10–11/12 |

Single-question testing hides these differences. The harness exposes them. Results vary slightly run to run (the model is random), so a one-question difference is noise.

### E1: Failure autopsy

```
 REVIEW line ─▶ which layer failed?
   (a) retrieval miss     right file not retrieved
   (b) generation error   right context, wrong or "don't know" answer
   (c) judge error        judge said faithful/unfaithful wrongly
   (d) metric too strict  correct answer, keyword check disagrees
```
Findings:
- **(d)** the golden set said `cancellations.md` but the file is `Cancellations.md` (a case bug), and "not refundable" didn't match "non-refundable".
- **(b)** the 3B model sometimes answered "I don't have that information" despite correct context.
- **Lenient passes:** wrong answers that still contain a keyword pass the A check.

### E2: Judge the judge

```
 context + fake answer ("90 days")        ─▶ judge ─▶ must say UNFAITHFUL
 context + true paraphrase ("within a week") ─▶ judge ─▶ must say FAITHFUL
                         × 5 trials each
```

| Judge | Unfaithful rejected | Faithful accepted |
|---|---|---|
| Original | 0/5 | 5/5 |
| Improved prompt | 5/5 | 3/5 |

**Root cause of the original failure:** `"FAITHFUL" in reply` is also true for "UNFAITHFUL". The fix is to check `UNFAITHFUL` first. The improved prompt also checks every number, period and condition, and allows paraphrase.

**Remaining limit:** the 3B model is inconsistent on paraphrases. A larger judge model is needed. Because of this, the F numbers in the top-k runs are unreliable.

### E3: Poison the well

```
 refunds.md (7/30 days) + old_refunds_2023.md (90 days)
        └── both retrieved, both look relevant ──▶ model confused / wrong
```
Result: retrieval 12 → 11 and answers 12 → 9. A retrieval score can't catch stale content because it measures **topic similarity, not currency or authority**.

**Metadata fix (prose):** store `status`, `effective_date` and `version` per chunk. At query time filter to `status = current` (a Qdrant payload filter), keep the newest version per policy, pass dates to the prompt, and archive old files at ingestion. The poisoned file was deleted after the test.

### E4: top-k economics

See the table in Stage 4. Context stops helping at **k = 3**. Each extra chunk costs about `tokens_per_chunk × price / 1M` per query. In our KB a chunk is about 40 tokens. At an *assumed* $0.15 per 1M input tokens, that is about $6 per million queries per chunk. A local model has no token cost but adds latency.

### E5: Citations

Prompt now ends answers with `[source.md]`. A `citation_rate` metric measures the fraction citing a retrieved file (11/12 in our run).

**Why citations reduce harm even if hallucinations stay the same:**
- Users and auditors can verify a claim against the cited file.
- Wrong answers trace to a source, so you can fix a stale or wrong document.
- Missing citations signal low trust.

**Caveats found:** the model cited a file while saying "I don't have that information", and it invented `[COD.md]`. The check should reject citations that aren't retrieved files and cited "don't know" answers.

---

## 5. When to use each technique

| Technique | Use when |
|---|---|
| RAG | The model must answer from private or changing documents it was not trained on |
| Chunk tuning | Answers are fragmentary (too small) or noisy (too large) |
| Golden set | Always, before changing any parameter or model |
| LLM judge | You need to score free text at scale; always validate the judge itself |
| Keyword check | Cheap and deterministic, but strict or lenient; pair with other signals |
| Metadata filters | Documents have versions, owners or access levels |
| Citations | Users need to verify answers (support, legal, medical) |
| MLflow | Comparing more than two runs or configurations |

---

## 6. Final recommended configuration

`chunk_size=60, overlap=15, top_k=3, llama3.2:3b`: 12/12 retrieval and 12/12 answers on the clean KB.

## 7. Known limitations and next steps

1. Judge is weak (3B): use a stronger judge model.
2. Keyword checks are brittle: accept negations and synonyms (for example "not refundable"), or use an LLM grader.
3. KB is tiny: top-k and chunk effects are partly hidden. Add more documents and harder questions.
4. Citation check accepts any one valid citation: require all citations to be valid and reject cited "don't know".
5. Add metadata filtering (E3) to the index.
6. Results vary between runs: repeat runs and average.
7. The `ImportError: sys.meta_path is None` at exit is a harmless Qdrant shutdown message.

## 8. Quick command reference

```
source ../../.venv/bin/activate
python rag_pipeline.py --chunk-size 60 --overlap 15 --top-k 3 --question "..."
python evaluate_rag.py --chunk-size 60 --top-k 3
python judge_test.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
