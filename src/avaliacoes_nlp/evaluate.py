"""Métricas de classificação, calibração, escolha de limiar e drift (PSI)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def best_threshold(y, p) -> float:
    """Limiar que maximiza F1 na validação (nunca no teste)."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def classification_report(y, p, threshold: float) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    yhat = p >= threshold
    hard = bool(np.isin(p, [0.0, 0.5, 1.0]).all())  # LLM devolve rótulo, não probabilidade
    nan = float("nan")
    return {
        "ROC-AUC": float(roc_auc_score(y, p)) if not hard else nan,
        "PR-AUC": float(average_precision_score(y, p)) if not hard else nan,
        "F1": float(f1_score(y, yhat)),
        "Precisão": float(precision_score(y, yhat, zero_division=0)),
        "Recall": float(recall_score(y, yhat)),
        "Brier": float(brier_score_loss(y, np.clip(p, 0, 1))) if not hard else nan,
        "ECE": expected_calibration_error(y, p) if not hard else nan,
        "Limiar": threshold,
    }


def psi(expected, actual, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index. Regra prática: < 0,1 estável; 0,1-0,25 atenção; > 0,25 drift."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + eps
    a = np.histogram(actual, edges)[0] / len(actual) + eps
    return float(np.sum((a - e) * np.log(a / e)))
