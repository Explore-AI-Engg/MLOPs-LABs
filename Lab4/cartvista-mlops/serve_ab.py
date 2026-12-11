"""Serve champion and challenger behind one endpoint, 90/10 split."""
import random

import mlflow.pyfunc
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict
from prometheus_client import Counter, make_asgi_app

SPLIT = 0.10          # fraction of traffic the challenger receives


class Customer(BaseModel):
    model_config = ConfigDict(extra="allow")
 
AB_PRED = Counter(
    "ab_predictions_total", "predictions by variant and outcome",
    ["variant", "outcome"])
 
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    state["champion"] = mlflow.pyfunc.load_model(
        "models:/cartvista-churn@champion")
    state["challenger"] = mlflow.pyfunc.load_model(
        "models:/cartvista-churn@challenger")
    yield

app = FastAPI(title="CartVista A/B Router", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())
 
@app.post("/predict")
def predict(customer: Customer):
    variant = "challenger" if random.random() < SPLIT else "champion"
    df = pd.DataFrame([customer.model_dump()])
    pred = int(state[variant].predict(df)[0])
    AB_PRED.labels(variant=variant, outcome=str(pred)).inc()
    return {"churn_prediction": pred, "variant": variant}
