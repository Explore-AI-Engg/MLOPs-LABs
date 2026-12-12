"""CartVista churn scoring microservice (FastAPI + MLflow registry)."""
import json
import logging
import os
import time
from pathlib import Path
import mlflow, mlflow.sklearn, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app
 
REGISTRY_DB = Path("mlflow.db")
TRACKING_URI = f"sqlite:///{REGISTRY_DB.as_posix()}"
MODEL_NAME, ALIAS = "cartvista-churn", "champion"
MODEL_EXPORT_DIR = os.environ.get("MODEL_EXPORT_DIR")
logger = logging.getLogger(__name__)
 
app = FastAPI(title="CartVista Churn Service", version="1.0")
 
# ---- typed request contract: the API *is* this class ----
class Customer(BaseModel):
    tenure_months:    int   = Field(ge=0, le=120)
    monthly_spend:    float = Field(ge=0)
    orders_per_month: int   = Field(ge=0)
    support_tickets:  int   = Field(ge=0)
    uses_discounts:   int   = Field(ge=0, le=1)
    app_sessions:     int   = Field(ge=0)
 
class BatchRequest(BaseModel):
    customers: list[Customer]
 
state = {}
 
@app.on_event("startup")
def load_model():
    state.clear()
    try:
        if MODEL_EXPORT_DIR:
            export = Path(MODEL_EXPORT_DIR)
            metadata = json.loads(
                (export / "registry_metadata.json").read_text(encoding="utf-8")
            )
            if not isinstance(metadata, dict) or not {
                "model", "alias", "version", "run_id"
            }.issubset(metadata):
                raise ValueError("Export metadata is missing required fields")
            if metadata["model"] != MODEL_NAME or metadata["alias"] != ALIAS:
                raise ValueError("Export metadata does not identify cartvista-churn@champion")
            version, run_id = metadata["version"], metadata["run_id"]
            model = mlflow.sklearn.load_model(str(export))
        else:
            if not REGISTRY_DB.is_file():
                raise FileNotFoundError(f"MLflow registry database not found: {REGISTRY_DB}")
            mlflow.set_tracking_uri(TRACKING_URI)
            model = mlflow.sklearn.load_model(
                f"models:/{MODEL_NAME}@{ALIAS}")
            mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
            version, run_id = mv.version, mv.run_id
    except (MlflowException, OSError, ValueError):
        logger.exception("Model loading failed; API is starting in degraded mode")
        return
    state.update(model=model, version=version, run_id=run_id)
    print(f"Loaded {MODEL_NAME} v{version} (run {run_id[:8]})")


def require_model():
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model unavailable")
    return state["model"]
 
@app.get("/health")
def health():
    loaded = "model" in state
    return {"status": "ok" if loaded else "degraded", "model_loaded": loaded}
 
@app.get("/model-info")
def model_info():
    require_model()
    return {"model": MODEL_NAME, "alias": ALIAS,
            "version": state["version"], "run_id": state["run_id"]}
 
@app.post("/predict")
def predict(customer: Customer):
    t0 = time.perf_counter()
    model = require_model()
    df = pd.DataFrame([customer.model_dump()])
    with LATENCY.time():
        pred = int(model.predict(df)[0])
    PREDICTIONS.labels(outcome=str(pred)).inc()
    TICKETS_IN.set(customer.support_tickets)
    churn_class = list(model.classes_).index(1)
    probability = float(model.predict_proba(df)[0, churn_class])
    ms = (time.perf_counter() - t0) * 1000
    return {"churn_prediction": pred,
            "churn_probability": probability,
            "model_version": state["version"],
            "inference_ms": round(ms, 2)}
 
@app.post("/predict-batch")
def predict_batch(batch: BatchRequest):
    if not batch.customers:
        raise HTTPException(422, "empty batch")
    model = require_model()
    df = pd.DataFrame([c.model_dump() for c in batch.customers])
    preds = model.predict(df)
    return {"predictions": [int(p) for p in preds],
            "count": len(preds), "model_version": state["version"]} 

# --- three metric types = three questions ---
PREDICTIONS = Counter(
    "churn_predictions_total",
    "How many predictions, split by outcome",
    ["outcome"])                       # Counter: how often?
LATENCY = Histogram(
    "churn_inference_seconds",
    "Inference latency distribution",
    buckets=[.005, .01, .025, .05, .1, .25])   # Histogram: how slow?
TICKETS_IN = Gauge(
    "churn_input_support_tickets",
    "support_tickets value of the last request")  # Gauge: what now?
 
# mount the exporter:  GET /metrics
app.mount("/metrics", make_asgi_app())
