"""API de inferência.

    uv run uvicorn avaliacoes_nlp.api:app --port 8000
    curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
         -d '{"texts": ["Produto chegou quebrado e ninguém responde"]}'
"""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[2] / "models"))

app = FastAPI(title="Classificador de avaliações (não recomendaria?)", version="1.0.0")


@lru_cache(maxsize=1)
def load_model():
    path = MODEL_DIR / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Modelo não encontrado em {path}. Rode o treino primeiro.")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    return joblib.load(path), meta


class PredictRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    prob_nao_recomenda: float
    nao_recomenda: bool


class PredictResponse(BaseModel):
    model_version: str
    threshold: float
    predictions: list[Prediction]
    latency_ms: float


@app.get("/health")
def health() -> dict:
    try:
        _, meta = load_model()
        return {"status": "ok", "model_version": meta["version"]}
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    model, meta = load_model()
    texts = [t.strip() for t in req.texts]
    if any(not t for t in texts):
        raise HTTPException(422, "Textos vazios não são permitidos")
    t0 = time.perf_counter()
    probs = model.predict_proba(texts)[:, 1]
    thr = meta["threshold"]
    return PredictResponse(
        model_version=meta["version"],
        threshold=thr,
        predictions=[Prediction(prob_nao_recomenda=round(float(p), 4), nao_recomenda=bool(p >= thr)) for p in probs],
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )
