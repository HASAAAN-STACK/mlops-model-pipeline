"""FastAPI model server with input validation, health check and batch prediction.

Run:  uvicorn src.serve:app --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))

app = FastAPI(title="Tumor Classifier API", version="1.0.0",
              description="Predicts whether a breast tumor is benign from 30 diagnostic features.")


class Record(BaseModel):
    features: dict[str, float] = Field(..., description="Feature name -> value (all 30 features required)")


class Batch(BaseModel):
    records: list[Record] = Field(..., min_length=1, max_length=1000)


@lru_cache
def bundle() -> dict:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run `python -m src.train` first.")
    return joblib.load(MODEL_PATH)


def _frame(records: list[Record]) -> pd.DataFrame:
    feats = bundle()["features"]
    rows = []
    for i, r in enumerate(records):
        missing = [f for f in feats if f not in r.features]
        if missing:
            raise HTTPException(422, f"record {i}: missing features {missing[:5]}{'...' if len(missing) > 5 else ''}")
        rows.append([r.features[f] for f in feats])
    return pd.DataFrame(rows, columns=feats)


@app.get("/health")
def health():
    b = bundle()
    return {"status": "ok", "model": b["name"], "n_features": len(b["features"])}


@app.get("/features")
def features():
    return {"features": bundle()["features"]}


@app.post("/predict")
def predict(batch: Batch):
    X = _frame(batch.records)
    proba = bundle()["model"].predict_proba(X)[:, 1]
    return {"predictions": [
        {"label": "benign" if p >= 0.5 else "malignant", "prob_benign": round(float(p), 4)} for p in proba
    ]}
