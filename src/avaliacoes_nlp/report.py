"""Relatório: results.md + figuras + MODEL_CARD.md."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_calibration(y, p, path: Path):
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    df = pd.DataFrame({"y": y, "p": p, "b": idx}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=TEXT2, linestyle="--", linewidth=1, label="Calibração perfeita")
    ax.plot(df["p"], df["y"], color=SERIES[0], marker="o", markersize=5, linewidth=2, label="Modelo (teste)")
    ax.set_xlabel("Probabilidade prevista")
    ax.set_ylabel("Frequência observada")
    ax.set_title("Calibração do modelo")
    ax.legend(fontsize=9, loc="upper left")
    _save(fig, path)


def fig_benchmark(bench: pd.DataFrame, path: Path):
    b = bench.sort_values("F1")
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(b) + 1.2))
    bars = ax.barh(b["Abordagem"], b["F1"], color=SERIES[0], height=0.55)
    ax.bar_label(
        bars,
        labels=[f"F1 {f:.3f} · {ms:,.1f} ms/texto" for f, ms in zip(b["F1"], b["ms por texto"], strict=True)],
        fontsize=8,
        color=TEXT,
        padding=3,
    )
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("F1 na classe 'não recomenda' (mesma amostra de teste)")
    ax.set_title("Qualidade x custo por abordagem")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def fig_topics(topic_df: pd.DataFrame, path: Path):
    t = topic_df.sort_values("Participação (%)")
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(t) + 1.2))
    labels = [
        f"{tema}  ({', '.join(kw.split(', ')[:3])})" for tema, kw in zip(t["Tema"], t["Palavras-chave"], strict=True)
    ]
    bars = ax.barh(labels, t["Participação (%)"], color=SERIES[1], height=0.6)
    ax.bar_label(bars, fmt="%.0f%%", fontsize=8, color=TEXT, padding=3)
    ax.set_xlabel("% das avaliações negativas (tema dominante)")
    ax.set_title("Do que os clientes reclamam? (temas NMF; nome sugerido por LLM)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def fig_daily(te: pd.DataFrame, p: np.ndarray, threshold: float, path: Path):
    d = te.assign(pred=(p >= threshold)).groupby(te["date"].dt.date).agg(obs=("label", "mean"), pred=("pred", "mean"))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(d.index, d["obs"] * 100, color=TEXT, linewidth=1.6, label="Observada")
    ax.plot(d.index, d["pred"] * 100, color=SERIES[0], linewidth=2, label="Prevista pelo modelo")
    ax.set_ylabel("% não recomendaria")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.set_title("Monitoramento: taxa diária de não-recomendação no teste (maio/2018)")
    ax.legend(fontsize=9)
    _save(fig, path)


def build(reports: Path, splits, te, p_test, threshold, test_metrics, by_cat, bench, topic_df, drift, meta):
    figs = reports / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig_calibration(te["label"].to_numpy(), p_test, figs / "calibracao.png")
    fig_benchmark(bench, figs / "benchmark.png")
    fig_topics(topic_df, figs / "temas.png")
    fig_daily(te, p_test, threshold, figs / "monitoramento_diario.png")
    bench.to_csv(reports / "benchmark.csv", index=False)
    topic_df.to_csv(reports / "topics.csv", index=False)

    sizes = {k: f"{len(v):,} ({v['label'].mean():.1%} não recomendam)" for k, v in splits.items()}
    md = [
        "# Resultados",
        "",
        "## Dados",
        "",
        *[f"- **{k}** ({' a '.join(data_range)}): {sizes[k]}" for k, data_range in meta_periods(meta).items()],
        "",
        "## Modelo de produção (TF-IDF + Regressão Logística) — teste completo (maio/2018)",
        "",
        pd.DataFrame([test_metrics]).to_markdown(index=False, floatfmt=".3f"),
        "",
        "### Por categoria (>= 500 avaliações no teste, ordenado pelo F1)",
        "",
        by_cat.to_markdown(floatfmt=".3f"),
        "",
        "## Benchmark: qualidade x custo (mesma amostra de teste)",
        "",
        bench.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Temas nas avaliações negativas",
        "",
        topic_df.to_markdown(index=False, floatfmt=".1f"),
        "",
        "## Drift (abril → maio)",
        "",
        pd.Series(drift).to_frame("valor").to_markdown(floatfmt=".3f"),
        "",
        "## Termos mais associados a cada classe",
        "",
        f"- **Não recomenda:** {', '.join(meta['top_terms']['nao_recomenda'][:15])}",
        f"- **Recomenda:** {', '.join(meta['top_terms']['recomenda'][:15])}",
        "",
    ]
    (reports / "results.md").write_text("\n".join(md), encoding="utf-8")


def meta_periods(meta) -> dict:
    return {
        "train": meta["train_period"],
        "valid": meta["valid_period"],
        "test": ["2018-05-01", "2018-06-01"],
    }
