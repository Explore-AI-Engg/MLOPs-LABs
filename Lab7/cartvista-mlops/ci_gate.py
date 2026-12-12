"""Run the golden-set harness; exit non-zero if below thresholds.

Thresholds are calibrated from 3 healthy and 3 sabotaged runs (of 12):
  retrieval: healthy 12,12,12      answers: healthy 10,10,11
  faithful : healthy 4,6,7 (3B judge is noisy; sabotage 5,8,9 overlaps it)
  cited    : healthy 10-12, sabotaged 0-1  -> the reliable sabotage detector
"""
import sys, subprocess, re

THRESHOLDS = {"retrieval": 10, "answers": 8, "faithful": 3, "cited": 8}  # of 12

out = subprocess.run([sys.executable, "evaluate_rag.py"],
                     capture_output=True, text=True).stdout
print(out)
m = re.search(r"retrieval=(\d+)/\d+\s+answers=(\d+)/\d+\s+faithful=(\d+)/\d+"
              r"\s+cited=(\d+)/\d+", out)
if not m:
    print("QUALITY GATE FAILED: could not parse evaluate_rag.py output")
    sys.exit(1)
scores = dict(zip(THRESHOLDS, map(int, m.groups())))
fails = {k: v for k, v in scores.items() if v < THRESHOLDS[k]}
if fails:
    print(f"QUALITY GATE FAILED: {fails} (thresholds {THRESHOLDS})")
    sys.exit(1)
print("Quality gate passed.")
