"""Train, evaluate and register a classifier.

- Compares several candidate models with cross-validation
- Logs params, metrics and the model to MLflow (local ./mlruns by default)
- Saves the best model + a metrics report to ./artifacts
- Fails (non-zero exit) if the best model is below the quality gate, so CI blocks bad models

Usage:  python -m src.train [--min-f1 0.95]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
SEED = 42


def candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=1.0))]
        ),
        "random_forest": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))]
        ),
        "gradient_boosting": Pipeline(
            [("clf", GradientBoostingClassifier(random_state=SEED))]
        ),
    }


def load_data():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED), list(X.columns)


def evaluate(model, X_test, y_test) -> dict[str, float]:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }


def main(min_f1: float = 0.95, use_mlflow: bool = True) -> dict:
    (X_train, X_test, y_train, y_test), features = load_data()

    mlflow = None
    if use_mlflow:
        try:
            import mlflow as _mlflow

            mlflow = _mlflow
            mlflow.set_experiment("tumor-classifier")
        except ImportError:
            print("mlflow not installed - skipping experiment tracking")

    results = {}
    for name, model in candidates().items():
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
        model.fit(X_train, y_train)
        metrics = {"cv_f1_mean": float(np.mean(cv)), "cv_f1_std": float(np.std(cv)), **evaluate(model, X_test, y_test)}
        results[name] = (model, metrics)
        print(f"{name:22s} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        if mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, **{k: str(v) for k, v in model.get_params().items() if "__" in k and len(str(v)) < 100}})
                mlflow.log_metrics(metrics)

    best_name = max(results, key=lambda n: results[n][1]["cv_f1_mean"])
    best_model, best_metrics = results[best_name]

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": features, "name": best_name}, ARTIFACTS / "model.joblib")
    report = {"best_model": best_name, "metrics": best_metrics, "quality_gate_min_f1": min_f1,
              "all": {n: m for n, (_, m) in results.items()}}
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"\nBest model: {best_name}  test F1={best_metrics['f1']:.4f}")

    if best_metrics["f1"] < min_f1:
        raise SystemExit(f"Quality gate failed: F1 {best_metrics['f1']:.4f} < {min_f1}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--min-f1", type=float, default=0.95)
    p.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args()
    main(min_f1=a.min_f1, use_mlflow=not a.no_mlflow)
