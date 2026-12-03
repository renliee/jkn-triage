import os
import time
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from jkn_triage.pii import mask

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/champion.joblib"))

app = FastAPI(title="JKN Review Triage", version="0.1.0")
app.mount("/metrics", make_asgi_app())

PREDICTIONS = Counter("triage_predictions_total", "Jumlah prediksi per kategori", ["category"])
LATENCY = Histogram("triage_request_seconds", "Lama memproses satu request /predict")
LOW_CONF = Counter("triage_low_confidence_total", "Prediksi dengan confidence < 0.5")

_model = None
_model_mtime = None


def get_model():
    global _model, _model_mtime
    if not MODEL_PATH.exists():
        raise HTTPException(503, f"model belum ada di {MODEL_PATH}")
    mtime = MODEL_PATH.stat().st_mtime
    if _model is None or mtime != _model_mtime:
        _model, _model_mtime = joblib.load(MODEL_PATH), mtime
    return _model


class PredictIn(BaseModel):
    reviews: list[str] = Field(..., min_length=1, max_length=500)


class Prediction(BaseModel):
    category: str
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists(), "model_path": str(MODEL_PATH)}


@app.post("/predict", response_model=list[Prediction])
def predict(body: PredictIn):
    start = time.perf_counter()
    model = get_model()
    texts = [mask(t) for t in body.reviews]
    proba = model.predict_proba(texts)
    out = []
    for row in proba:
        cat, conf = str(model.classes_[row.argmax()]), float(row.max())
        PREDICTIONS.labels(cat).inc()
        if conf < 0.5:
            LOW_CONF.inc()
        out.append(Prediction(category=cat, confidence=round(conf, 4)))
    LATENCY.observe(time.perf_counter() - start)
    return out
