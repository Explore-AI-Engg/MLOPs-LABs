# Lab 7 Report: vLLM Serving, Observability (Langfuse) and a CI Quality Gate

Reference document for CartVista's LLM stack: what each part does, why it exists, when to use it, and how to run it.

Hardware used: **Ollama on Apple M3 Pro (Metal), vLLM on Colab T4.**
vLLM needs an NVIDIA CUDA GPU, so it cannot run on a Mac. Ollama runs the local baseline.

---

## 1. Big picture

Lab 6 built the RAG answer and a golden-set evaluation. Lab 7 makes it production-like with three additions:

| Part | Question it answers | Tool |
|---|---|---|
| A. Serving and benchmark | How fast and how costly is the model under load? | Ollama (Mac), vLLM (Colab T4), `bench.py` |
| B. Observability | When an answer is bad, which stage failed? | Langfuse traces and scores |
| C. CI quality gate | Did a change make quality worse before it ships? | `ci_gate.py` (plus optional GitHub Actions) |

### Architecture flow

```
                 +--------------------- PART A: SERVING ----------------------+
                 |                                                            |
 bench.py -----> |  OpenAI-style API  --->  Ollama :11434/v1   (Mac, Metal)   |
 (c=1,4,8)       |                    --->  vLLM   :8010/v1    (Colab T4)     |
                 |  -> TTFT, tok/s per request, aggregate tok/s               |
                 +------------------------------------------------------------+

 User question
     |
     v
 +------------------- PART B: TRACED RAG (rag_traced.py) --------------------+
 |  trace "support-query"                                                    |
 |   |-- span retrieve : embed -> Qdrant top-k -> [source, score]            |
 |   '-- generation generate : prompt + Ollama -> answer, token usage        |
 +--------------------------------+------------------------------------------+
                                  |  Langfuse SDK (HTTP)
                                  v
                    Langfuse server :3000 (Docker: web, worker,
                    Postgres, ClickHouse, Redis, MinIO)
                                  ^
                                  |  trace.score(...)
 +------------------- PART C: QUALITY GATE -------------------------------+
 |  ci_gate.py -> evaluate_rag.py (12 golden questions)                    |
 |     scores: retrieval, answers, faithful, cited                         |
 |     below threshold -> exit 1 -> PR blocked                             |
 |  evaluate_rag.py --langfuse pushes the same scores to the dashboard     |
 +-------------------------------------------------------------------------+
```

---

## 2. Part A: serving and benchmark

### What
`bench.py` sends 12 questions to an OpenAI-compatible endpoint at a chosen concurrency (`c`) and reports:

| Metric | Meaning |
|---|---|
| TTFT p50 | Time to first token (median). Responsiveness as the user feels it. |
| tok/s per-req p50 | Decode speed one user sees. |
| aggregate tok/s | Total tokens per second across all users. Throughput and cost. |
| wall | Time for the whole batch. |

### Why
Per-user speed and total throughput are different things. A server can look fast for one user and still be expensive at 100 users. Aggregate tok/s drives the cost per query.

### Observed result (Ollama, qwen2.5:0.5b, M3 Pro)

| c | TTFT p50 | per-req tok/s | aggregate tok/s |
|---|---|---|---|
| 1 | 164 ms | 102.7 | 99.5 |
| 4 | 2324 ms | 36.1 | 128.7 |
| 8 | 4205 ms | 21.6 | 127.4 |

Aggregate throughput plateaus near 128 tok/s from c=4 and TTFT grows with c. This shows Ollama handles requests mostly one after another.
vLLM uses continuous batching, so its aggregate tok/s should keep rising with c on the T4.

### When to use which

| Situation | Choose |
|---|---|
| Laptop, one developer, quick experiments | Ollama |
| Many concurrent users, GPU server | vLLM |
| Mac without an NVIDIA GPU | Ollama only |

### Quantization finding (Ollama E1)
q4_K_M (397 MB) against q8_0 (531 MB): speed was equivalent (aggregate 86 to 103 tok/s, TTFT 2.5 to 3.3 s).
On 3 questions, q4 got 2/3 and q8 got 0/3 right. That is single-sample noise on a 0.5B model, not proof q8 is worse.
Rule: quantize to save memory, then measure quality with the golden set, not with a few anecdotes.

---

## 3. Part B: observability with Langfuse

### What
`rag_traced.py` wraps the RAG answer path in a **trace** with two children:

| Item | Type | Records |
|---|---|---|
| `retrieve` | span | the retrieved files and similarity scores |
| `generate` | generation | prompt, answer, input/output tokens, latency |

### Why
Without traces, a bad answer is a mystery. Was retrieval wrong, or did the model ignore good context? The trace shows both stages.

### The "3 pm complaint" workflow
1. Open the complaint's trace.
2. Look at `retrieve`: were the right chunks fetched, in what order? If not, retrieval is guilty.
3. If retrieval is right, look at `generate`: was the answer in the prompt? If yes, the model is guilty.
4. Check token counts and latency for oddities.

### Evidence from this lab

| Question | Retrieve | Generate | Guilty stage |
|---|---|---|---|
| "Is my delivery fee refundable after dispatch?" | right fact retrieved (ranked last) | anchored on the top chunk, wrong first sentence, 125 output tokens | generate |
| Return window with stale `old_refunds_2023.md` in the KB | stale chunk ranked 0.641 above current 0.621 | answered 30 days by luck | retrieve (index freshness) |

### Cost meter (E3)

| | Value |
|---|---|
| Avg tokens per query | about 237 in, about 32 out |
| 50k queries per month | 11.9M in, 1.6M out |
| API (assumed GPT-4o-mini prices $0.15 / $0.60 per 1M) | about $2.75 per month |
| Self-hosted T4 compute | about 3.5 GPU-hours, about $1.25 |
| Self-hosted always-on T4 | about $255 per month |
| Crossover | about 4.6M queries per month |

Recommendation: at 50k per month stay on the API. Self-host above roughly 4.6M per month, or when data privacy requires it. Replace 128 tok/s and the price with your Colab number and course price table.

### Scores in Langfuse (E5)
`python evaluate_rag.py --langfuse` runs each golden question as a `golden-eval` trace and attaches four scores (0 or 1):
`retrieval_hit`, `answer_correct`, `faithful`, `cited`.
Repeating the run builds a quality-over-time chart in the Dashboards page.

### What `cited` means
The answer contains `[file.md]` for a file that was really retrieved. It is a format check, not proof the answer is true. It is deterministic, so it makes a reliable gate signal.

---

## 4. Part C: CI quality gate

### What
`ci_gate.py` runs `evaluate_rag.py`, parses the final summary line and exits 1 if any score falls below its threshold.

### Why
Prompts, models, chunking and the KB change often. A gate catches silent quality loss before release.

### Calibrated thresholds (out of 12)

| Metric | Healthy runs | Sabotaged runs | Threshold |
|---|---|---|---|
| retrieval | 12, 12, 12 | 12 | 10 |
| answers | 10, 10, 11 | not tracked | 8 |
| faithful | 4, 6, 7 | 5, 8, 9 | 3 (a floor only) |
| cited | 10 to 12 | 0 to 1 | **8** (the real detector) |

The original guess of `faithful >= 9` failed even on healthy runs, because the 3B judge is noisy. A flaky gate gets deleted, which is worse than no gate.
So the gate uses `cited` as the detector and keeps `faithful` only as a collapse floor.

### Gate transcript ([ci_gate_transcript.txt](ci_gate_transcript.txt))

| Case | Result | Gate |
|---|---|---|
| Healthy | cited=12/12 | pass |
| Sabotaged (rules removed from prompt) | cited=1/12 | **fail** |
| Restored | cited=11/12 | pass |

### Optional GitHub Actions (not created yet)
Run `python ci_gate.py` in a workflow on pull requests. It needs Ollama available to the runner, so it suits a self-hosted runner or a stub model.

### Reflection: what is still ungated?
The `kb/` documents. A stale policy file passes every score above while giving wrong answers (E3 in Lab 6). A freshness check (effective date metadata) would be the gate for it.

---

## 5. Step-by-step execution

All commands run from `Exercise/Lab7/cartvista-mlops` unless noted. Each terminal needs the venv.

### Step 0: prerequisites
```
source ../../.venv/bin/activate
ollama list                    # llama3.2:3b, qwen2.5:0.5b, nomic-embed-text must be present
open -a Docker                 # Docker Desktop for Langfuse
```

### Step 1: Ollama benchmark (Mac)
```
python bench.py --base-url http://localhost:11434/v1 --model qwen2.5:0.5b --concurrency 1
python bench.py --base-url http://localhost:11434/v1 --model qwen2.5:0.5b --concurrency 4
python bench.py --base-url http://localhost:11434/v1 --model qwen2.5:0.5b --concurrency 8
```
Running `bench.py` without `--base-url` targets vLLM on port 8010 and gives "Connection refused" on the Mac.

### Step 2: vLLM on Colab T4
1. Upload [lab7_vllm_colab.ipynb](lab7_vllm_colab.ipynb) to Google Colab.
2. Runtime, Change runtime type, T4 GPU.
3. Run cells top to bottom: install vLLM, start the server in the background, run `bench.py` at c=1, 4 and 8.
4. Optional: the fp8 restart cell for the quantization comparison.
5. Copy the three result lines into your submission.

### Step 3: start Langfuse
```
cd langfuse
docker compose up -d
curl localhost:3000/api/public/health      # expect status OK
```
UI: http://localhost:3000, login `lab7@example.com` / `lab7-local-pass`, project `cartvista`.
Note: this compose file has `LANGFUSE_MIGRATION_V4_WRITE_MODE: dual` added, which the v2 SDK needs. Install the SDK with `pip install "langfuse<3"`.

### Step 4: traced RAG
```
cd cartvista-mlops
export LANGFUSE_HOST=http://localhost:3000
export LANGFUSE_PUBLIC_KEY=pk-lf-lab7-local
export LANGFUSE_SECRET_KEY=sk-lf-lab7-local
python rag_traced.py
```
The exports must be in the same terminal. Without them no traces arrive. Open **Tracing, Traces** in the UI and inspect `retrieve` and `generate`.

### Step 5: golden scores in Langfuse
```
python evaluate_rag.py --langfuse
```
Open **Scores** and **Dashboards**. Run it a few times to see a trend.

### Step 6: quality gate
```
python ci_gate.py ; echo "exit code: $?"
```
Sabotage test: remove the "Answer ONLY from the context" and citation lines from `PROMPT` in `rag_pipeline.py`, run the gate (expect exit 1), then restore the prompt and re-run (expect exit 0).

### Step 7: shut down
```
cd ../langfuse && docker compose down
```
Disk is tight, so use `docker compose down -v` to also delete the data once you no longer need the traces.

---

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Connection refused` in `bench.py` | defaults to the vLLM port | pass `--base-url http://localhost:11434/v1 --model qwen2.5:0.5b` |
| No traces in Langfuse | `LANGFUSE_*` not exported in this terminal | export them, rerun |
| Traces rejected (ingestion error) | Langfuse v4 server with the v2 SDK | `LANGFUSE_MIGRATION_V4_WRITE_MODE: dual` in compose |
| cited drops to about 1/12 unexpectedly | `PROMPT` left in its sabotaged state | restore the prompt |
| `model 'llama3.2:1b' not found` | model not pulled | use `llama3.2:3b` (set in `rag_pipeline.py`) |
| `ImportError: sys.meta_path is None` at exit | Qdrant shutdown noise | ignore |

---

## 7. Deliverables checklist

- [x] Ollama benchmark at c=1, 4, 8 and the quantization comparison
- [ ] vLLM benchmark on Colab T4 (user side), plus the finance numbers recomputed with it
- [x] Langfuse traces (retrieve and generate spans) and E2 evidence
- [ ] Langfuse trace screenshot
- [x] CI gate with calibrated thresholds and the healthy, sabotaged and restored transcript
- [x] E5 scores pushed to Langfuse
- [ ] Optional GitHub workflow
- [ ] Reflection answer (see Part C)
- [ ] State in the submission: "Ollama on Apple M3 Pro (Metal), vLLM on Colab T4."
