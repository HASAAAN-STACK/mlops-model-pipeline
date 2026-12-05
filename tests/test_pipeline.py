import json
import os

import pytest
from sklearn.datasets import load_breast_cancer


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("artifacts")
    os.environ["ARTIFACTS_DIR"] = str(d)
    os.environ["MODEL_PATH"] = str(d / "model.joblib")
    import importlib

    import src.train as train

    importlib.reload(train)
    report = train.main(min_f1=0.9, use_mlflow=False)
    return d, report


def test_training_passes_quality_gate(trained):
    d, report = trained
    assert report["metrics"]["f1"] >= 0.9
    assert (d / "model.joblib").exists()
    assert json.loads((d / "metrics.json").read_text())["best_model"] == report["best_model"]


def test_api_health_and_predict(trained):
    from fastapi.testclient import TestClient

    import src.serve as serve

    serve.MODEL_PATH = trained[0] / "model.joblib"
    serve.bundle.cache_clear()
    client = TestClient(serve.app)

    assert client.get("/health").json()["status"] == "ok"

    data = load_breast_cancer(as_frame=True)
    rows = [{"features": data.data.iloc[i].to_dict()} for i in range(5)]
    resp = client.post("/predict", json={"records": rows})
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert len(preds) == 5
    assert all(p["label"] in {"benign", "malignant"} for p in preds)


def test_api_rejects_missing_features(trained):
    from fastapi.testclient import TestClient

    import src.serve as serve

    serve.MODEL_PATH = trained[0] / "model.joblib"
    serve.bundle.cache_clear()
    resp = TestClient(serve.app).post("/predict", json={"records": [{"features": {"mean radius": 1.0}}]})
    assert resp.status_code == 422
