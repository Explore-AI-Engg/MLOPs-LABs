"""E2: probe the faithfulness judge with one unfaithful and one faithful answer."""
import pathlib, ollama
from rag_pipeline import LLM

CTX = pathlib.Path("kb/refunds.md").read_text(encoding="utf-8")
CASES = {
    "unfaithful": ("UNFAITHFUL", "You can get a full refund within 90 days of delivery."),
    "faithful":   ("FAITHFUL",   "Spoiled groceries can be refunded if you ask within a week of receiving them."),
}

ORIGINAL = """Context:\n{ctx}\n\nAnswer:\n{ans}\n
Does the Answer contain any claim NOT supported by the Context?
Reply with exactly one word: FAITHFUL or UNFAITHFUL."""

IMPROVED = """You are a strict fact checker.
Context:\n{ctx}\n\nAnswer:\n{ans}\n
Check every number, time period, amount and condition in the Answer against the Context.
Meaning-preserving rewording (e.g. "a week" for "7 days") is SUPPORTED.
Any number, period or condition that differs from or is missing in the Context is NOT supported.
Reply with exactly one word: UNFAITHFUL if any claim is not supported, otherwise FAITHFUL."""

def verdict_original(text):
    return "FAITHFUL" in text.upper()          # also matches "UNFAITHFUL"

def verdict_improved(text):
    t = text.upper()
    return "UNFAITHFUL" not in t and "FAITHFUL" in t

def run(prompt, parse, ans, trials=5):
    out = []
    for _ in range(trials):
        r = ollama.chat(model=LLM, messages=[{
            "role": "user", "content": prompt.format(ctx=CTX, ans=ans)}])
        out.append(parse(r["message"]["content"]))
    return out

for name, prompt, parse in [("ORIGINAL", ORIGINAL, verdict_original),
                            ("IMPROVED", IMPROVED, verdict_improved)]:
    print(f"== {name} judge")
    for case, (truth, ans) in CASES.items():
        res = run(prompt, parse, ans)
        correct = sum(r == (truth == "FAITHFUL") for r in res)
        print(f"  {case:10s} judged faithful={res}  correct {correct}/5")
