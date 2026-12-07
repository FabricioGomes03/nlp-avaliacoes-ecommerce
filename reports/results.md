# Resultados

## Dados

- **train** (2018-01-01 a 2018-04-01): 73,624 (25.3% não recomendam)
- **valid** (2018-04-01 a 2018-05-01): 28,902 (25.6% não recomendam)
- **test** (2018-05-01 a 2018-06-01): 24,541 (28.1% não recomendam)

## Modelo de produção (TF-IDF + Regressão Logística) — teste completo (maio/2018)

|   ROC-AUC |   PR-AUC |    F1 |   Precisão |   Recall |   Brier |   ECE |   Limiar |
|----------:|---------:|------:|-----------:|---------:|--------:|------:|---------:|
|     0.963 |    0.920 | 0.874 |      0.857 |    0.892 |   0.057 | 0.017 |    0.430 |

### Por categoria (>= 500 avaliações no teste, ordenado pelo F1)

| category                 |   ROC-AUC |    F1 |   Precisão |   Recall |
|:-------------------------|----------:|------:|-----------:|---------:|
| TV e Home Theater        |     0.955 | 0.824 |      0.799 |    0.850 |
| Games                    |     0.952 | 0.833 |      0.816 |    0.850 |
| Livros                   |     0.946 | 0.835 |      0.827 |    0.843 |
| Celulares e Smartphones  |     0.958 | 0.847 |      0.798 |    0.901 |
| Eletrodomésticos         |     0.952 | 0.860 |      0.852 |    0.867 |
| Casa e Construção        |     0.961 | 0.868 |      0.871 |    0.865 |
| Beleza e Perfumaria      |     0.964 | 0.868 |      0.843 |    0.894 |
| Eletroportáteis          |     0.965 | 0.870 |      0.866 |    0.874 |
| Utilidades Domésticas    |     0.975 | 0.883 |      0.880 |    0.887 |
| Automotivo               |     0.968 | 0.886 |      0.877 |    0.896 |
| Brinquedos               |     0.959 | 0.890 |      0.865 |    0.916 |
| Móveis                   |     0.957 | 0.897 |      0.884 |    0.911 |
| Informática e Acessórios |     0.961 | 0.898 |      0.885 |    0.912 |
| Cama, Mesa e Banho       |     0.973 | 0.903 |      0.878 |    0.929 |
| Informática              |     0.962 | 0.907 |      0.904 |    0.912 |
| Saúde                    |     0.970 | 0.915 |      0.919 |    0.912 |

## Benchmark: qualidade x custo (mesma amostra de teste)

| Abordagem                               |   ROC-AUC |   PR-AUC |    F1 |   Precisão |   Recall |   Brier |     ECE |   Limiar |   ms por texto | Hardware       |
|:----------------------------------------|----------:|---------:|------:|-----------:|---------:|--------:|--------:|---------:|---------------:|:---------------|
| TF-IDF + Regressão Logística            |     0.960 |    0.916 | 0.882 |      0.865 |    0.900 |   0.053 |   0.026 |    0.430 |          0.167 | CPU            |
| Embeddings bge-m3 + LR (treino n=15000) |     0.962 |    0.929 | 0.885 |      0.863 |    0.908 |   0.050 |   0.008 |    0.480 |         26.107 | GPU (RTX 4060) |
| TF-IDF + LR (treino n=15000)            |     0.956 |    0.903 | 0.869 |      0.859 |    0.878 |   0.060 |   0.023 |    0.410 |          0.167 | CPU            |
| LLM zero-shot qwen2.5:7b (sem treino)   |   nan     |  nan     | 0.848 |      0.762 |    0.956 | nan     | nan     |    0.500 |        211.387 | GPU (RTX 4060) |
| LLM zero-shot qwen2.5:3b (sem treino)   |   nan     |  nan     | 0.765 |      0.633 |    0.967 | nan     | nan     |    0.500 |        129.444 | GPU (RTX 4060) |

## Temas nas avaliações negativas

| Tema                 | Palavras-chave                                                                                      |   Participação (%) |
|:---------------------|:----------------------------------------------------------------------------------------------------|-------------------:|
| Bateria ruim         | pessimo, funciona, ruim, uso, nada, aparelho, dinheiro, celular                                     |               37.7 |
| Propaganda enganosa  | foto, propaganda, enganosa, original, propaganda enganosa, diferente, cor, veio                     |               12.5 |
| Atraso na entrega    | entrega, prazo, dia, prazo entrega, dias, demora, atraso, demora entrega                            |               10.6 |
| Produto não recebido | recebi, recebi recebi, mes, paguei, receber, aguardando, tenho, gostaria                            |                9.9 |
| Qualidade pessima    | qualidade, pessima, pessima qualidade, material, ruim, baixa, baixa qualidade, qualidade pessima    |                9.0 |
| Produto não chegou   | chegou, chegou chegou, quebrado, chegar, nunca, chegou quebrado, chegou defeito, nunca chegou       |                7.7 |
| Defeito veio         | defeito, veio, veio defeito, troca, defeito veio, quebrado, contato, devolucao                      |                7.6 |
| Entregue ainda       | entregue, entregue entregue, pedido, entregue recebi, dia, avaliacao, entregue dia, recebi entregue |                5.0 |

## Drift (abril → maio)

|                                |   valor |
|:-------------------------------|--------:|
| PSI score (abr→mai)            |   0.007 |
| PSI tamanho do texto (abr→mai) |   0.003 |
| Taxa de não-recomendação abr   |   0.256 |
| Taxa de não-recomendação mai   |   0.281 |
| Taxa prevista mai              |   0.293 |

## Termos mais associados a cada classe

- **Não recomenda:** nao gostei, nao recomendo, nao, nao funciona, pessimo, nao atendeu, ruim, nao vale, produto nao, nao recebi, muito pequeno, lento, horrivel, nao cumpre, baixa qualidade
- **Recomenda:** bom, otimo, muito bom, produto bom, excelente, otima, um pouco, so nao, de qualidade, boa, nao veio, nao trava, bem, top, perfeito
