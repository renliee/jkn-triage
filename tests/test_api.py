import time

import joblib
import pytest
from fastapi.testclient import TestClient

from jkn_triage.model import build_model


@pytest.fixture(scope="module")
def client(seed_df, tmp_path_factory, monkeypatch_module):
    model_path = tmp_path_factory.mktemp("m") / "champion.joblib"
    joblib.dump(build_model().fit(seed_df["text"], seed_df["label"]), model_path)
    from api import main

    monkeypatch_module.setattr(main, "MODEL_PATH", model_path)
    monkeypatch_module.setattr(main, "_model", None)
    return TestClient(main.app)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_valid_category(client):
    r = client.post("/predict", json={"reviews": ["kode otp tidak pernah masuk ke hp saya"]})
    assert r.status_code == 200
    body = r.json()
    assert body[0]["category"] in {"akun_login", "error_teknis", "layanan", "keluhan_umum", "bukan_keluhan"}
    assert 0 <= body[0]["confidence"] <= 1


def test_predict_rejects_empty_list(client):
    assert client.post("/predict", json={"reviews": []}).status_code == 422


def test_metrics_endpoint(client):
    client.post("/predict", json={"reviews": ["aplikasi bagus"]})
    assert "triage_predictions_total" in client.get("/metrics/").text


def test_latency_under_200ms_per_100_reviews(client):
    texts = ["antrean poli gigi gagal terus padahal sudah pagi"] * 100
    client.post("/predict", json={"reviews": texts})
    start = time.perf_counter()
    assert client.post("/predict", json={"reviews": texts}).status_code == 200
    assert time.perf_counter() - start < 0.2
