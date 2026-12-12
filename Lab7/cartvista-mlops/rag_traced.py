"""Lab 7 B2: RAG answer path with Langfuse tracing (retrieve + generate spans)."""
import ollama
from langfuse import Langfuse
from qdrant_client import QdrantClient
from rag_pipeline import chunk_docs, build_index, retrieve, PROMPT, LLM

lf = Langfuse()          # reads LANGFUSE_HOST / PUBLIC_KEY / SECRET_KEY

def answer_traced(question, client, top_k, name="support-query", return_trace=False):
    trace = lf.trace(name=name, input=question)
    span = trace.span(name="retrieve", input=question)
    hits = retrieve(question, client, top_k)
    span.end(output=[{"src": p["source"], "score": round(s, 3)}
                     for p, s in hits])
    ctx = "\n---\n".join(f"[{p['source']}] {p['text']}" for p, _ in hits)
    prompt = PROMPT.format(context=ctx, question=question)
    gen = trace.generation(name="generate", model=LLM, input=prompt)
    resp = ollama.chat(model=LLM,
        messages=[{"role": "user", "content": prompt}])
    out = resp["message"]["content"]
    gen.end(output=out, usage={
        "input": resp.get("prompt_eval_count", 0),
        "output": resp.get("eval_count", 0)})
    trace.update(output=out)
    return (out, hits, trace) if return_trace else (out, hits)

if __name__ == "__main__":
    client = QdrantClient(path="./qdrant_local")
    build_index(chunk_docs("kb", 60, 15), client)
    for q in ["How long do I have to return milk that arrived spoiled?",
              "What is the fee to cancel after my order is packed?",
              "Is delivery free for an order of Rs 1200?",
              "How much does CartVista Plus cost?",
              "Do you sell mobile phones?"]:       # out-of-scope probe
        ans, hits = answer_traced(q, client, 3)
        print("Q:", q, "\nA:", " ".join(ans.split()), "\n")
    lf.flush()
