# 🛒 NLP em avaliações de e-commerce: classificador em produção, temas de reclamação e MLOps

> **EN summary:** End-to-end NLP project on ~130k real Brazilian Portuguese product reviews (B2W-Reviews01).
> A TF-IDF + logistic regression model predicts whether the customer would **not** recommend the product
> (F1 0.87, ROC-AUC 0.96, well calibrated) on a **temporal** hold-out. A cost/quality benchmark shows it
> **matches multilingual embeddings at about 150× lower latency and beats zero-shot LLMs** (7B/3B, running
> locally). NMF surfaces complaint themes, with names suggested by a local LLM. The project ships with
> MLflow tracking, a FastAPI service, Docker, PSI drift monitoring, tests and CI.

Este projeto usa cerca de **130 mil avaliações reais de clientes** da Americanas (dataset público
[B2W-Reviews01](https://github.com/americanas-tech/b2w-reviews01)) para responder a duas perguntas de negócio:

1. **Dá para identificar automaticamente o cliente insatisfeito**, que não recomendaria o produto, só pelo
   texto da avaliação? A resposta orienta, por exemplo, uma fila de atendimento proativo.
2. **Do que os clientes insatisfeitos reclamam?**

A ideia é tratar isso como um produto: o modelo é escolhido por **qualidade e custo**, é servido por uma
API, monitorado contra drift e tem cada experimento rastreado.

## Resultados principais

**Modelo em produção** (TF-IDF de palavras e caracteres + Regressão Logística), avaliado no **teste
temporal** de maio/2018, com 24.541 avaliações nunca vistas:

| ROC-AUC | PR-AUC | F1 | Precisão | Recall | ECE (calibração) |
|--:|--:|--:|--:|--:|--:|
| 0,963 | 0,920 | 0,874 | 0,857 | 0,892 | 0,017 |

### Qualidade × custo: precisa de LLM?

As abordagens foram comparadas na mesma amostra de 1.000 avaliações do teste:

| Abordagem | F1 | Latência por texto | Hardware |
|:--|--:|--:|:--|
| **TF-IDF + Regressão Logística** | **0,882** | **0,2 ms** | CPU |
| Embeddings bge-m3 + Regressão Logística | 0,885 | 26 ms | GPU |
| LLM zero-shot qwen2.5 7B | 0,848 | 211 ms | GPU |
| LLM zero-shot qwen2.5 3B | 0,765 | 129 ms | GPU |

![Benchmark](reports/figures/benchmark.png)

**Decisão:** o modelo linear vai para produção.
- **Empata com os embeddings** (a diferença de 0,003 no F1 está dentro do ruído com n = 1.000) e é
  **cerca de 150 vezes mais rápido**, rodando em CPU.
- **Os LLMs sem treino perdem dos dois.** Eles têm recall alto, mas precisão baixa: marcam como "não
  recomenda" muitas avaliações neutras ou mistas. Além disso, custam cerca de 1.000 vezes mais por
  previsão.
- **O modelo linear é interpretável**, com termos explicáveis para o negócio ("não funciona", "não
  recebi", "péssimo"), e muito barato de re-treinar.

### Do que os clientes reclamam?

Os temas foram extraídos com **NMF** sobre as avaliações negativas. Um **LLM local** sugere um nome para
cada tema, a partir das palavras-chave e de exemplos reais.

![Temas](reports/figures/temas.png)

- **Cerca de um terço das reclamações (33%) é sobre logística**: atraso, não recebimento, "consta como
  entregue mas não chegou". É um problema operacional, não do produto, e os temas conseguem separá-lo.
- **"Propaganda enganosa"** (produto diferente da foto ou da descrição) é o segundo maior tema, com 13%.
  É um sinal acionável para o time de catálogo.
- ⚠️ **Os nomes gerados pelo LLM precisam de revisão humana.** O maior tema, cujas palavras são
  "péssimo, funciona, ruim, aparelho", foi batizado de "Bateria ruim", um nome específico demais para um
  tema genérico de "não funciona". Por isso o gráfico mostra o nome **junto** das palavras-chave.

### Monitoramento

![Monitoramento](reports/figures/monitoramento_diario.png)

- **PSI** do score entre abril (validação) e maio (teste): **0,007**, ou seja, estável (o limiar de
  atenção é 0,1).
- **A taxa prevista de não recomendação acompanha a observada dia a dia** (29,3% contra 28,1% no mês).
- O `models/metadata.json` guarda a distribuição de referência do score, para calcular o PSI em produção.

Resultados completos, por categoria e com os termos mais associados a cada classe, estão em
[reports/results.md](reports/results.md).

## Decisões de modelagem

- **Divisão temporal, não aleatória.** Treino de janeiro a março, validação em abril e teste em maio,
  simulando o modelo em produção diante do futuro.
- **O limiar de decisão** (0,43) é escolhido na validação para maximizar o F1, e **nunca no teste**.
- **N-gramas de caracteres (3 a 5)**, além dos de palavras, dão robustez a erros de digitação e à falta de
  acentos, muito comuns em avaliações ("nao recomendo", "pessimo").
- **Contrato de dados.** `validate()` falha cedo se o esquema, as notas ou os rótulos mudarem.
- **Deduplicação** por avaliador e texto, para evitar vazamento entre treino e teste.

## MLOps

| Componente | Como |
|:--|:--|
| Rastreamento de experimentos | MLflow (busca do hiperparâmetro C, métricas e artefatos) |
| Artefato do modelo | `models/model.joblib` + `metadata.json` (versão, limiar, métricas, referência de drift) |
| Serviço | FastAPI: `POST /predict` (lote de até 1.000 textos) e `GET /health` |
| Container | `Dockerfile` com healthcheck; o modelo vai dentro da imagem (artefato imutável) |
| Qualidade | testes (dados, modelo, métricas, API), ruff e CI no GitHub Actions |
| Monitoramento | PSI do score e do tamanho do texto, taxa prevista × observada |

## Como reproduzir

Requer [uv](https://docs.astral.sh/uv/). O benchmark com embeddings e LLM requer também o
[Ollama](https://ollama.com) (`ollama pull bge-m3 qwen2.5:7b qwen2.5:3b`).

```bash
uv sync
uv run python -m avaliacoes_nlp.train --skip-llm   # só o modelo de produção (~2 min, sem GPU)
uv run python -m avaliacoes_nlp.train              # tudo, incluindo o benchmark com LLM (~20 min)
uv run pytest

# servir o modelo
uv run uvicorn avaliacoes_nlp.api:app --port 8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"texts": ["Chegou quebrado e ninguém responde", "Excelente, chegou antes do prazo"]}'

# ou em container
docker build -t avaliacoes-nlp . && docker run -p 8000:8000 avaliacoes-nlp

# ver os experimentos
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Estrutura

```
src/avaliacoes_nlp/
  data.py       download, contrato de dados, limpeza, divisão temporal
  models.py     TF-IDF + LR, embeddings (Ollama), LLM zero-shot
  evaluate.py   métricas, calibração (ECE), escolha de limiar, PSI
  topics.py     NMF + nomes de temas sugeridos por LLM
  train.py      pipeline completo com MLflow
  report.py     tabelas e figuras
  api.py        FastAPI
models/         modelo treinado + metadados
reports/        resultados e figuras
tests/          testes de dados, modelo, métricas e API
```

## Limitações

- **Os dados são de 2018**, num único varejista. O vocabulário e os padrões de reclamação mudam com o tempo.
- **O rótulo "recomendaria a um amigo"** é declarado pelo próprio cliente e às vezes contradiz a nota ou o texto.
- **O LLM foi testado só em zero-shot.** Exemplos no prompt (few-shot) ou fine-tuning reduziriam a
  diferença, mas não o custo por previsão.

**Dados:** B2W-Reviews01 (Real, Oshiro & Mafra, 2019), licença CC BY-NC-SA 4.0. Código: licença MIT.
