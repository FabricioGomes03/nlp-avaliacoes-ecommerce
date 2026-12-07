"""Modelos de classificação: TF-IDF + LR (produção), embeddings + LR e LLM zero-shot."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from avaliacoes_nlp import _http  # noqa: F401

OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434")


def tfidf_lr(C: float = 4.0, max_features: int = 200_000) -> Pipeline:
    """N-gramas de palavras (1-2) + n-gramas de caracteres (3-5, robustos a erros de digitação)."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=max_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=max_features, sublinear_tf=True
                ),
            ),
        ]
    )
    clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
    return Pipeline([("features", features), ("clf", clf)])


def top_terms(model: Pipeline, n: int = 20) -> dict[str, list[str]]:
    """Termos (de palavra) com maior peso para cada classe: interpretabilidade do modelo."""
    word = model.named_steps["features"].transformer_list[0][1]
    vocab = np.array(word.get_feature_names_out())
    coefs = model.named_steps["clf"].coef_[0][: len(vocab)]
    order = np.argsort(coefs)
    return {"nao_recomenda": vocab[order[::-1][:n]].tolist(), "recomenda": vocab[order[:n]].tolist()}


# ------------------------------------------------------------------ embeddings
def embed(texts: list[str], model: str = "bge-m3", batch_size: int = 16) -> np.ndarray:
    out = []
    with requests.Session() as s:
        for i in range(0, len(texts), batch_size):
            r = s.post(f"{OLLAMA}/api/embed", json={"model": model, "input": texts[i : i + batch_size]}, timeout=600)
            if not r.ok:
                raise RuntimeError(f"Erro no embedding: {r.text[:300]}")
            out.extend(r.json()["embeddings"])
    arr = np.asarray(out, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


# ------------------------------------------------------------------ LLM zero-shot
ZERO_SHOT = """Você analisa avaliações de produtos de um e-commerce brasileiro.
O cliente que escreveu a avaliação abaixo RECOMENDARIA o produto a um amigo?
Responda só com JSON: {{"recomenda": true}} ou {{"recomenda": false}}

Avaliação: \"\"\"{text}\"\"\""""


def llm_zero_shot(texts: list[str], model: str = "qwen2.5:7b") -> tuple[np.ndarray, float]:
    """Retorna (rótulo 1 = não recomenda; 0.5 se a resposta for inválida, latência média em s)."""
    preds, t0 = [], time.perf_counter()
    with requests.Session() as s:
        for text in texts:
            r = s.post(
                f"{OLLAMA}/v1/chat/completions",
                json={
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 20,
                    "seed": 42,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": ZERO_SHOT.format(text=text[:2000])}],
                },
                timeout=300,
            )
            r.raise_for_status()
            try:
                rec = json.loads(r.json()["choices"][0]["message"]["content"])["recomenda"]
                preds.append(0.0 if rec else 1.0)
            except (json.JSONDecodeError, KeyError, TypeError):
                preds.append(0.5)
    return np.asarray(preds), (time.perf_counter() - t0) / max(len(texts), 1)
