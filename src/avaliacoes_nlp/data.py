"""Download, validação e divisão temporal do B2W-Reviews01.

Fonte: https://github.com/americanas-tech/b2w-reviews01 (CC BY-NC-SA 4.0)
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import requests

from avaliacoes_nlp import _http  # noqa: F401

log = logging.getLogger(__name__)

URL = "https://raw.githubusercontent.com/americanas-tech/b2w-reviews01/main/B2W-Reviews01.csv"

REQUIRED = {
    "submission_date": "object",
    "review_title": "object",
    "review_text": "object",
    "overall_rating": "int64",
    "recommend_to_a_friend": "object",
    "site_category_lv1": "object",
}

# Divisão temporal: treino jan-mar, validação abr (limiar e calibração), teste mai.
SPLITS = {
    "train": ("2018-01-01", "2018-04-01"),
    "valid": ("2018-04-01", "2018-05-01"),
    "test": ("2018-05-01", "2018-06-01"),
}


def download(raw_dir: Path) -> Path:
    path = raw_dir / "B2W-Reviews01.csv"
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        log.info("Baixando B2W-Reviews01 (~50 MB)")
        r = requests.get(URL, timeout=600)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


class DataValidationError(ValueError):
    pass


def validate(df: pd.DataFrame) -> None:
    """Checagens mínimas de contrato de dados (falham alto e cedo)."""
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise DataValidationError(f"Colunas ausentes: {sorted(missing)}")
    bad_rating = ~df["overall_rating"].between(1, 5)
    if bad_rating.any():
        raise DataValidationError(f"{bad_rating.sum()} notas fora de 1..5")
    labels = set(df["recommend_to_a_friend"].dropna().unique())
    if not labels <= {"Yes", "No"}:
        raise DataValidationError(f"Rótulos inesperados: {labels}")
    if df["review_text"].isna().mean() > 0.10:
        raise DataValidationError("Mais de 10% de textos vazios")


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    validate(df)
    df = df.dropna(subset=["review_text", "recommend_to_a_friend"]).copy()
    df["date"] = pd.to_datetime(df["submission_date"])
    title = df["review_title"].fillna("").str.strip()
    df["text"] = (title + ". " + df["review_text"].str.strip()).str.strip(". ")
    df["label"] = (df["recommend_to_a_friend"] == "No").astype(int)  # 1 = NÃO recomendaria
    n0 = len(df)
    df = df.drop_duplicates(subset=["reviewer_id", "text"])
    log.info("Removidas %d duplicatas", n0 - len(df))
    df["category"] = df["site_category_lv1"].fillna("Desconhecida")
    keep = ["date", "text", "label", "overall_rating", "category", "product_id"]
    return df[keep].reset_index(drop=True)


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for name, (a, b) in SPLITS.items():
        out[name] = df[(df["date"] >= a) & (df["date"] < b)].reset_index(drop=True)
    return out
