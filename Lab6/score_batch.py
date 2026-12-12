"""Container entrypoint: score a CSV of customers with the baked-in model."""
from pathlib import Path
import sys, pandas as pd
from skops.io import load
 
IN_PATH  = sys.argv[1] if len(sys.argv) > 1 else "/data/churn_data.csv"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "/data/scored.csv"
 
if IN_PATH == "/data/churn_data.csv" and not Path(IN_PATH).exists():
    nested_input = Path("/data/cartvista-mlops/churn_data.csv")
    if nested_input.is_file():
        IN_PATH = str(nested_input)
        print(f"Using input CSV from Lab2 layout: {IN_PATH}", file=sys.stderr)

model = load("/app/model_export/model.skops", trusted=["sklearn.tree._tree.Tree"])
df = pd.read_csv(IN_PATH)
features = df.drop(columns=["churn"], errors="ignore")
df["churn_pred"] = model.predict(features)
df.to_csv(OUT_PATH, index=False)
print(f"Scored {len(df)} customers -> {OUT_PATH} "
      f"(predicted churners: {int(df.churn_pred.sum())})")
