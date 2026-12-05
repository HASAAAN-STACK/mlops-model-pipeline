# ⚙️ End-to-End MLOps Pipeline: Train → Track → Serve → Ship

A production-style machine learning pipeline: model selection with cross-validation, experiment tracking with **MLflow**, a **quality gate** that blocks weak models, a validated **FastAPI** prediction service, a **Docker** image, and **GitHub Actions** CI/CD that runs the whole thing on every push.

Use case: classifying breast tumors as benign or malignant from 30 diagnostic features (Wisconsin dataset, bundled with scikit-learn, so no downloads are needed).

## Pipeline

```
          ┌─────────── GitHub Actions on every push ───────────┐
 data ──► train 3 models ──► 5-fold CV ──► pick best ──► quality gate (F1 ≥ 0.95)
              │                                   │
              ▼                                   ▼
        MLflow tracking                 artifacts/model.joblib + metrics.json
                                                  │
                        tests ◄───────────────────┤
                                                  ▼
                          Docker image ──► container smoke test (/health)
```

| Stage | What it does |
|---|---|
| `src/train.py` | Compares Logistic Regression, Random Forest and Gradient Boosting with 5-fold CV, logs every run to MLflow, saves the best model and a metrics report, and exits non-zero if it misses the quality gate |
| `src/serve.py` | FastAPI service with `/health`, `/features` and batch `/predict` (up to 1,000 rows), with Pydantic validation and clear 422 errors for missing features |
| `tests/` | Trains in a temp dir, checks the gate, and tests the API end-to-end |
| `Dockerfile` | Self-contained image that trains at build time and serves with uvicorn, plus a health check |
| `.github/workflows/ci.yml` | Train → test → upload model artifacts → build Docker image → run it and hit `/health` |

## Run locally

```bash
pip install -r requirements.txt
python -m src.train                 # trains, logs to ./mlruns, saves ./artifacts
mlflow ui                           # compare runs at http://localhost:5000
uvicorn src.serve:app --port 8000   # API docs at http://localhost:8000/docs
python -m pytest -q
```

Or with Docker:

```bash
docker build -t tumor-api . && docker run -p 8000:8000 tumor-api
```

## Example request

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"records": [{"features": {"mean radius": 13.5, "...": 0.0}}]}'
```

Use `GET /features` to list the 30 required feature names.

> This is an engineering demo, not a medical device.
