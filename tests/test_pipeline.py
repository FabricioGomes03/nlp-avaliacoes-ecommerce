import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from avaliacoes_nlp import api, data, models
from avaliacoes_nlp.evaluate import best_threshold, classification_report, expected_calibration_error, psi

POS = ["produto ótimo, chegou rápido, recomendo", "excelente qualidade, adorei", "muito bom, vale a pena"]
NEG = ["veio quebrado e não trocaram", "péssimo, não funciona, quero devolver", "nunca chegou, horrível"]


def _raw(n=4):
    return pd.DataFrame(
        {
            "submission_date": ["2018-01-05", "2018-04-10", "2018-05-02", "2018-05-03"][:n],
            "reviewer_id": ["a", "b", "c", "d"][:n],
            "product_id": ["1", "2", "3", "4"][:n],
            "review_title": ["Bom", None, "Ruim", "Ok"][:n],
            "review_text": ["gostei muito do produto", "chegou rápido", "veio quebrado", "normal"][:n],
            "overall_rating": [5, 4, 1, 3][:n],
            "recommend_to_a_friend": ["Yes", "Yes", "No", "Yes"][:n],
            "site_category_lv1": ["Casa", "Casa", "Informática", None][:n],
        }
    )


def test_validate_rejects_bad_rating():
    df = _raw()
    df.loc[0, "overall_rating"] = 9
    with pytest.raises(data.DataValidationError):
        data.validate(df)


def test_validate_rejects_missing_column():
    with pytest.raises(data.DataValidationError):
        data.validate(_raw().drop(columns="review_text"))


def test_load_and_temporal_split(tmp_path):
    path = tmp_path / "x.csv"
    _raw().to_csv(path, index=False)
    df = data.load(path)
    assert df.loc[0, "text"] == "Bom. gostei muito do produto"
    assert df.loc[1, "text"] == "chegou rápido"
    assert df["label"].tolist() == [0, 0, 1, 0]
    s = data.split(df)
    assert [len(s[k]) for k in ("train", "valid", "test")] == [1, 1, 2]
    assert s["train"]["date"].max() < s["valid"]["date"].min() <= s["test"]["date"].min()


def test_tfidf_lr_learns_toy_sentiment():
    m = models.tfidf_lr(C=10).set_params(features__word__min_df=1, features__char__min_df=1)
    m.fit(POS * 5 + NEG * 5, [0] * 15 + [1] * 15)
    p = m.predict_proba(["chegou quebrado, péssimo", "ótimo, recomendo"])[:, 1]
    assert p[0] > 0.5 > p[1]


def test_metrics_helpers():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    assert classification_report(y, p, 0.5)["F1"] == 1.0
    assert 0.4 <= best_threshold(y, p) <= 0.6
    assert expected_calibration_error(y, y.astype(float)) == 0
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(1.5, 1, size=5000)) > 0.25


@pytest.fixture()
def client(tmp_path, monkeypatch):
    m = models.tfidf_lr(C=10).set_params(features__word__min_df=1, features__char__min_df=1)
    m.fit(POS * 5 + NEG * 5, [0] * 15 + [1] * 15)
    import joblib

    joblib.dump(m, tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(json.dumps({"version": "test", "threshold": 0.5}))
    monkeypatch.setattr(api, "MODEL_DIR", tmp_path)
    api.load_model.cache_clear()
    yield TestClient(api.app)
    api.load_model.cache_clear()


def test_api_predict(client):
    r = client.post("/predict", json={"texts": ["veio quebrado, péssimo", "ótimo, recomendo"]})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "test"
    assert [p["nao_recomenda"] for p in body["predictions"]] == [True, False]


def test_api_rejects_empty(client):
    assert client.post("/predict", json={"texts": ["  "]}).status_code == 422
    assert client.post("/predict", json={"texts": []}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"
