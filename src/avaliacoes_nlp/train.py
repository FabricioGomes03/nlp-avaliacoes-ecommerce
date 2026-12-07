"""Pipeline completo: dados -> treino (MLflow) -> avaliação -> benchmark -> temas -> drift -> relatório.

uv run python -m avaliacoes_nlp.train                 # tudo
uv run python -m avaliacoes_nlp.train --skip-llm      # sem os experimentos com LLM/embeddings
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from avaliacoes_nlp import data, models, report, topics
from avaliacoes_nlp.evaluate import best_threshold, classification_report, psi

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
log = logging.getLogger("train")


def train_production(splits: dict[str, pd.DataFrame]) -> tuple:
    """Busca de C na validação, com cada execução registrada no MLflow."""
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("avaliacoes-nlp")
    tr, va = splits["train"], splits["valid"]
    best = None
    for C in (1.0, 4.0, 16.0):
        with mlflow.start_run(run_name=f"tfidf_lr_C{C}"):
            t0 = time.perf_counter()
            m = models.tfidf_lr(C=C).fit(tr["text"], tr["label"])
            p = m.predict_proba(va["text"])[:, 1]
            pr_auc = average_precision_score(va["label"], p)
            mlflow.log_params({"model": "tfidf_lr", "C": C, "n_train": len(tr)})
            mlflow.log_metrics({"valid_pr_auc": pr_auc, "fit_seconds": time.perf_counter() - t0})
            log.info("C=%s PR-AUC valid=%.4f", C, pr_auc)
            if best is None or pr_auc > best[0]:
                best = (pr_auc, C, m, p)
    _, C, model, p_valid = best
    threshold = best_threshold(va["label"], p_valid)
    return model, C, threshold, p_valid


def benchmark(splits, model, threshold, n_test: int, n_train_emb: int, skip_llm: bool, seed: int = 42):
    """Compara abordagens na MESMA amostra de teste: qualidade x latência x custo."""
    test = splits["test"].sample(n_test, random_state=seed)
    rows = []

    t0 = time.perf_counter()
    p = model.predict_proba(test["text"])[:, 1]
    ms = (time.perf_counter() - t0) / len(test) * 1000
    rows.append(
        {
            "Abordagem": "TF-IDF + Regressão Logística",
            **classification_report(test["label"], p, threshold),
            "ms por texto": ms,
            "Hardware": "CPU",
        }
    )
    if skip_llm:
        return pd.DataFrame(rows), test

    # Embeddings (bge-m3) + LR, treinado numa amostra (custo de embedding)
    tr = splits["train"].sample(n_train_emb, random_state=seed)
    va = splits["valid"].sample(min(4000, len(splits["valid"])), random_state=seed)
    log.info("Gerando embeddings (%d textos)", len(tr) + len(va) + len(test))
    E_tr, E_va = models.embed(tr["text"].tolist()), models.embed(va["text"].tolist())
    t0 = time.perf_counter()
    E_te = models.embed(test["text"].tolist())
    emb_ms = (time.perf_counter() - t0) / len(test) * 1000
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(E_tr, tr["label"])
    thr = best_threshold(va["label"], clf.predict_proba(E_va)[:, 1])
    rows.append(
        {
            "Abordagem": f"Embeddings bge-m3 + LR (treino n={n_train_emb})",
            **classification_report(test["label"], clf.predict_proba(E_te)[:, 1], thr),
            "ms por texto": emb_ms,
            "Hardware": "GPU (RTX 4060)",
        }
    )

    # Referência justa: TF-IDF treinado no mesmo volume reduzido
    small = models.tfidf_lr(C=4.0).fit(tr["text"], tr["label"])
    thr_s = best_threshold(va["label"], small.predict_proba(va["text"])[:, 1])
    rows.append(
        {
            "Abordagem": f"TF-IDF + LR (treino n={n_train_emb})",
            **classification_report(test["label"], small.predict_proba(test["text"])[:, 1], thr_s),
            "ms por texto": ms,
            "Hardware": "CPU",
        }
    )

    for llm in ("qwen2.5:7b", "qwen2.5:3b"):
        log.info("LLM zero-shot %s", llm)
        preds, lat = models.llm_zero_shot(test["text"].tolist(), model=llm)
        rows.append(
            {
                "Abordagem": f"LLM zero-shot {llm} (sem treino)",
                **classification_report(test["label"], preds, 0.5),
                "ms por texto": lat * 1000,
                "Hardware": "GPU (RTX 4060)",
            }
        )
    return pd.DataFrame(rows), test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--n-bench", type=int, default=1000)
    ap.add_argument("--n-train-emb", type=int, default=15000)
    ap.add_argument("--reuse-bench", action="store_true", help="reaproveita reports/benchmark.csv")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    df = data.load(data.download(ROOT / "data/raw"))
    splits = data.split(df)
    log.info("Tamanhos: %s", {k: len(v) for k, v in splits.items()})

    model, C, threshold, p_valid = train_production(splits)
    te = splits["test"]
    p_test = model.predict_proba(te["text"])[:, 1]
    test_metrics = classification_report(te["label"], p_test, threshold)
    log.info("Teste: %s", test_metrics)

    by_cat = (
        te.assign(p=p_test)
        .groupby("category")
        .filter(lambda g: len(g) >= 500 and g["label"].nunique() == 2)
        .groupby("category")
        .apply(lambda g: pd.Series(classification_report(g["label"], g["p"], threshold)), include_groups=False)[
            ["ROC-AUC", "F1", "Precisão", "Recall"]
        ]
        .sort_values("F1")
    )

    # ---------------- artefatos do modelo
    version = datetime.now(UTC).strftime("%Y%m%d%H%M")
    joblib.dump(model, MODELS / "model.joblib", compress=3)
    meta = {
        "version": version,
        "model": "tfidf_word12_char35 + LogisticRegression",
        "C": C,
        "threshold": threshold,
        "label": "1 = cliente NÃO recomendaria o produto",
        "train_period": data.SPLITS["train"],
        "valid_period": data.SPLITS["valid"],
        "test_metrics": test_metrics,
        "score_reference": {  # distribuição de referência para monitorar drift em produção
            "quantiles": np.quantile(p_valid, np.linspace(0, 1, 11)).tolist(),
        },
        "top_terms": models.top_terms(model),
    }
    (MODELS / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with mlflow.start_run(run_name=f"final_C{C}"):
        mlflow.log_params({"C": C, "threshold": threshold})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if not np.isnan(v)})
        mlflow.log_artifact(str(MODELS / "metadata.json"))

    # ---------------- drift: validação (abr) x teste (mai)
    drift = {
        "PSI score (abr→mai)": psi(p_valid, p_test),
        "PSI tamanho do texto (abr→mai)": psi(splits["valid"]["text"].str.len(), te["text"].str.len()),
        "Taxa de não-recomendação abr": float(splits["valid"]["label"].mean()),
        "Taxa de não-recomendação mai": float(te["label"].mean()),
        "Taxa prevista mai": float((p_test >= threshold).mean()),
    }

    # ---------------- benchmark e temas
    if args.reuse_bench and (REPORTS / "benchmark.csv").exists():
        bench = pd.read_csv(REPORTS / "benchmark.csv")
    else:
        bench, _ = benchmark(splits, model, threshold, args.n_bench, args.n_train_emb, args.skip_llm)
    neg = splits["train"].query("label == 1")["text"].reset_index(drop=True)
    W, words = topics.fit_topics(neg)
    names = topics.name_topics(words, W, neg) if not args.skip_llm else [" / ".join(w[:3]) for w in words]
    topic_df = pd.DataFrame(
        {
            "Tema": names,
            "Palavras-chave": [", ".join(w[:8]) for w in words],
            "Participação (%)": np.bincount(W.argmax(1), minlength=len(words)) / len(W) * 100,
        }
    )
    topic_df = topic_df.sort_values("Participação (%)", ascending=False)

    report.build(REPORTS, splits, te, p_test, threshold, test_metrics, by_cat, bench, topic_df, drift, meta)
    log.info("Pronto. Modelo versão %s salvo em models/", version)


if __name__ == "__main__":
    main()
