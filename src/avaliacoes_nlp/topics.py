"""Descoberta de temas nas avaliações negativas (NMF) com nomes gerados por LLM local."""

from __future__ import annotations

import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd
import requests
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434")

STOPWORDS_PT = """
a ao aos aquela aquele aquilo as até com como da das de dela dele deles depois do dos e é ela ele
eles em entre era eram essa esse esta está estava este eu foi foram há isso isto já la lhe lhes
mais mas me mesmo meu minha muito muita na nas nem no nos nós o os ou para pela pelas pelo pelos
por porque pra pro qual quando que quem se sem ser seu seus sua suas são só também te tem tinha um
uma umas uns você vocês vou estou ter ser sendo the produto produtos americanas compra comprei loja
site
""".split()

NAME_PROMPT = """Um grupo de avaliações NEGATIVAS de um e-commerce é descrito pelas palavras-chave e
exemplos abaixo. Dê um nome curto (2 a 4 palavras, em português, com espaços) para o problema comum.
O nome DEVE ser coerente com as palavras-chave; use pelo menos uma delas.
Responda só com JSON: {{"nome": "..."}}

Palavras-chave (da mais para a menos importante): {words}
Exemplos:
{examples}"""


def _strip(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


# Negações e advérbios de tempo dominariam todos os temas sem dizer QUAL é o problema.
TOPIC_EXTRA_STOP = "nao ainda hoje agora ja ate pois bem bom gostei recomendo achei posso avaliar momento".split()


def fit_topics(texts: pd.Series, n_topics: int = 8, seed: int = 42):
    stop = sorted({_strip(w.lower()) for w in STOPWORDS_PT} | set(TOPIC_EXTRA_STOP))
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=10,
        max_df=0.5,
        stop_words=stop,
        strip_accents="unicode",
        max_features=30000,
        token_pattern=r"(?u)\b[^\W\d_]{2,}\b",  # sem números (datas, valores)
    )
    X = vec.fit_transform(texts)
    nmf = NMF(n_components=n_topics, init="nndsvda", random_state=seed, max_iter=400)
    W = nmf.fit_transform(X)
    vocab = np.array(vec.get_feature_names_out())
    words = [vocab[np.argsort(-comp)[:12]].tolist() for comp in nmf.components_]
    return W, words


def name_topics(words: list[list[str]], W: np.ndarray, texts: pd.Series, model: str = "qwen2.5:7b") -> list[str]:
    """Sugere um nome por tema com o LLM. Nomes repetidos recebem a palavra-chave principal."""
    names: list[str] = []
    for k, ws in enumerate(words):
        examples = "\n".join(f"- {texts.iloc[i][:200]}" for i in np.argsort(-W[:, k])[:5])
        prompt = NAME_PROMPT.format(words=", ".join(ws[:10]), examples=examples)
        try:
            r = requests.post(
                f"{OLLAMA}/v1/chat/completions",
                json={
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 40,
                    "seed": 42,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=300,
            )
            r.raise_for_status()
            name = json.loads(r.json()["choices"][0]["message"]["content"])["nome"].strip()
            name = re.sub(r"[-_]+", " ", name)
            name = name[:1].upper() + name[1:].lower()
        except (requests.RequestException, json.JSONDecodeError, KeyError, AttributeError):
            name = " / ".join(ws[:3])  # fallback sem LLM
        if name.lower() in (n.lower() for n in names):
            name = f"{name} ({ws[0]})"
        names.append(name)
    return names
