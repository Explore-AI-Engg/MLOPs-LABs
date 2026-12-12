"""Score the pipeline on the golden set; log everything to MLflow."""
import mlflow, ollama
from qdrant_client import QdrantClient
from rag_pipeline import chunk_docs, build_index, answer, LLM
from golden_set import GOLDEN
 
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--chunk-size", type=int, default=60)
ap.add_argument("--overlap", type=int, default=None)   # default: chunk/4
ap.add_argument("--top-k", type=int, default=3)
ap.add_argument("--langfuse", action="store_true")   # push per-question scores to Langfuse
_a = ap.parse_args()
CHUNK, TOPK = _a.chunk_size, _a.top_k
if _a.langfuse:
    from rag_traced import answer_traced, lf
OVERLAP = _a.overlap if _a.overlap is not None else CHUNK // 4   # config under test
 
JUDGE_PROMPT = """You are a strict fact checker.
Context:\n{ctx}\n\nAnswer:\n{ans}\n
Check every number, time period, amount and condition in the Answer against the Context.
Meaning-preserving rewording (e.g. "a week" for "7 days") is SUPPORTED.
Any number, period or condition that differs from or is missing in the Context is NOT supported.
Reply with exactly one word: UNFAITHFUL if any claim is not supported, otherwise FAITHFUL."""
 
def judge(ctx, ans):
    r = ollama.chat(model=LLM, messages=[{
        "role": "user", "content": JUDGE_PROMPT.format(ctx=ctx, ans=ans)}])
    t = r["message"]["content"].upper()
    return "UNFAITHFUL" not in t and "FAITHFUL" in t
 
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("cartvista-rag-eval")
 
client = QdrantClient(path="./qdrant_local")
build_index(chunk_docs("kb", CHUNK, OVERLAP), client)
 
def cited(ans, srcs):
    """True if the answer cites at least one retrieved file, e.g. [refunds.md]."""
    a = ans.lower()
    return any(f"[{s.lower()}]" in a for s in set(srcs))

hit = ans_ok = faithful = cites = 0
with mlflow.start_run(run_name=f"eval-cs{CHUNK}-k{TOPK}"):
    mlflow.log_params({"chunk_size": CHUNK, "overlap": OVERLAP, "top_k": TOPK})
    for g in GOLDEN:
        if _a.langfuse:
            a, hits, tr = answer_traced(g["q"], client, TOPK, name="golden-eval", return_trace=True)
        else:
            a, hits = answer(g["q"], client, TOPK)
        srcs = [p["source"] for p, _ in hits]
        ctx = " ".join(p["text"] for p, _ in hits)
        r_hit = (g["src"] is None) or (g["src"] in srcs)
        a_ok  = any(m.lower() in a.lower() for m in g["must"])
        f_ok  = judge(ctx, a)
        c_ok  = cited(a, srcs)
        if _a.langfuse:
            for nm, v in (("retrieval_hit", r_hit), ("answer_correct", a_ok),
                          ("faithful", f_ok), ("cited", c_ok)):
                tr.score(name=nm, value=float(v))
        hit += r_hit; ans_ok += a_ok; faithful += f_ok; cites += c_ok
        status = "PASS" if (r_hit and a_ok and f_ok) else "REVIEW"
        print(f"[{status}] Q: {g['q']}")
        print(f"   expected source : {g['src']}   -> retrieved: {sorted(set(srcs))}  (R:{int(r_hit)})")
        print(f"   answer must have: {g['must']}  (A:{int(a_ok)})")
        print(f"   model answer    : {' '.join(a.split())}  (F:{int(f_ok)} C:{int(c_ok)})\n")
    n = len(GOLDEN)
    mlflow.log_metrics({"retrieval_hit_rate": hit / n,
                        "answer_accuracy": ans_ok / n,
                        "faithfulness": faithful / n,
                        "citation_rate": cites / n})
    print(f"\nretrieval={hit}/{n}  answers={ans_ok}/{n}  faithful={faithful}/{n}  cited={cites}/{n}")
if _a.langfuse:
    lf.flush()
