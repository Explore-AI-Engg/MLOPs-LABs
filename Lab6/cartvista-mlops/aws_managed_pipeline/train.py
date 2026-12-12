"""Train CartVista churn model inside a SageMaker training job."""
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score
from sklearn.model_selection import train_test_split
import joblib


def main() -> None:
    train_dir = Path(os.environ["SM_CHANNEL_TRAIN"])
    output_dir = Path(os.environ["SM_MODEL_DIR"])
    evaluation_dir = Path(os.environ["SM_OUTPUT_DATA_DIR"])

    data_files = sorted(train_dir.glob("*.csv"))
    if not data_files:
        raise FileNotFoundError(f"No CSV training data found in {train_dir}")

    data = pd.read_csv(data_files[0])
    if "churn" not in data.columns:
        raise ValueError("Training data must contain a 'churn' column")

    features = data.drop(columns=["churn"])
    target = data["churn"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42, stratify=target
    )

    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = model.predict(x_test)
    metrics = {
        "test_auc": float(roc_auc_score(y_test, probabilities)),
        "test_precision": float(precision_score(y_test, predictions)),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    (evaluation_dir / "evaluation.json").write_text(
        json.dumps({"metrics": metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
