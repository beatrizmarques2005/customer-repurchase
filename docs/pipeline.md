# Pipeline

Como o código em `src/` transforma os CSV em modelos e previsões. Para o detalhe de cada função, ver as docstrings; para o que cada chave do config faz, ver [`config.md`](config.md). Lido do código em 2026-11-18.

## 1. Visão geral

O projeto é um **modelo em duas fases** (*hurdle model*):

1. **Classificador:** a compra leva a outra compra nos próximos 90 dias? (`repeat_purchase_90d`)
2. **Regressor:** se sim, quanto gasta nesse período? (`spend_next_90d`). Treinado só em clientes que voltaram. Na previsão, o gasto é 0 sempre que o classificador diz "não volta".

Tudo arranca do `main.py`, que lê o `config.yaml` e chama um de três comandos:

| Comando | Função | O que faz |
|---|---|---|
| `python main.py train [--task ...] [--tune]` | `train.run_train` | treina, avalia com CV e guarda os modelos |
| `python main.py predict` | `predict.run_predict` | prevê o `test.csv` e escreve a submissão do Kaggle |
| `python main.py client --input <json>` ou `client k=v ...` | `client.run_client` | prevê **uma** compra e imprime o resultado em JSON |

## 2. Fluxo

```mermaid
flowchart TD
    CSV["train.csv / test.csv"] --> P["data.purchases<br/>junta clientes.csv"]
    CLI["client: JSON ou key=value"] --> A["data.attach_customers"]
    P --> E["preprocessing.clean_training_rows<br/>(só treino: tira 65 linhas vazias)"]
    P --> MF
    A --> MF
    E --> MF["features.make_features<br/>clean → engineer_features → select_and_type"]
    MF --> |treino| CV["evaluate: CV temporal<br/>(+ tuning.tune com --tune)"]
    CV --> FIT["fit final em todas as linhas"]
    FIT --> J["models/classifier.joblib<br/>models/regressor.joblib"]
    J --> INF["predict.infer"]
    MF --> |test / client| INF
    INF --> OUT["outputs/submission.csv<br/>outputs/regression_predictions.csv<br/>ou JSON no ecrã"]
```

## 3. Sem estado vs. com estado (porque não há leakage)

O pré-processamento está dividido em duas metades:

| Metade | Onde | Aprende com os dados? | Quando corre |
|---|---|---|---|
| **Sem estado**: limpeza (`validity_rules` → NaN), flags, `custo_ratio`, mês/dia da semana, seleção e tipos das colunas | `features.make_features` (usa `cleaning` e `preprocessing`) | Não: regras fixas no config | Uma vez, sobre o frame todo, **antes** da CV |
| **Com estado**: `log1p` opcional, imputação (+ indicadores de missing), scaler opcional, agrupamento de categorias raras, encoding | `preprocessing.make_preprocessor`, passo `prep` do `Pipeline` de `models.make_pipeline` | Sim: medianas, categorias frequentes, etc. | **Dentro** de cada fold da CV (ajustado só no treino do fold) |

Como a metade sem estado não aprende nada, aplicá-la antes da CV não deixa passar informação da validação para o treino. A metade com estado vai dentro do `Pipeline`, por isso o `cross_validate` volta a ajustá-la em cada fold.

## 4. `train`

`train.run_train`, por tarefa (`classification` e/ou `regression`):

1. `data.purchases(..., "train")` lê o treino e junta as colunas `clientes.keep`.
2. `preprocessing.clean_training_rows` remove as linhas totalmente vazias (6 534 → 6 469).
3. Escolhe as linhas elegíveis: as que têm o alvo preenchido. Na regressão, também `repeat_purchase_90d == 1`, o que dá 3 425 linhas; as 229 com `repeat = 1` e gasto nulo ficam de fora.
4. `features.make_features` dá a matriz `x` (32 numéricas + 8 categóricas).
5. `evaluate.ordered` ordena por `purchase_date` (a CV temporal precisa disso).
6. Com `--tune`: `tuning.tune` corre o Optuna sobre `tuning.search_spaces.<tarefa>.<modelo>`, avaliando cada tentativa por `cv.<tarefa>.selection_metric`.
7. `models.make_pipeline` constrói `prep → model` com os parâmetros do config (e os do tuning, se houver).
8. `evaluate.evaluate` faz a CV (`TimeSeriesSplit`, 5 folds, `gap` 200) e grava `results/<tarefa>_cv.csv`, com a média de treino, de validação e o gap por cada métrica de `cv.<tarefa>.metrics`.
9. Ajusta o pipeline em **todas** as linhas elegíveis e grava `models/classifier.joblib` ou `models/regressor.joblib`.
10. Atualiza `results/run_report.json` (linhas usadas, origem do alvo, parâmetros, CV; com `--tune`, também `tuning_metric` e `best_cv_objective`).

O `observed_future_spend` (proxy do gasto) só é usado se a coluna `spend_next_90d` **não existir** no `train.csv`. Como existe, hoje nunca corre.

## 5. `predict` e `client`

Os dois usam `predict.infer`:

1. Carrega os dois `.joblib`.
2. `make_features` sobre as compras (a mesma função do treino, por isso as colunas são as mesmas).
3. `probabilidade = classifier.predict_proba(x)[:, 1]` e `decisão = probabilidade >= threshold`.
4. O gasto só é previsto onde a decisão é 1 (com mínimo 0); no resto fica 0. Assim as duas saídas são coerentes.

O `run_predict` também confirma que os IDs do teste coincidem, em número e ordem, com os do `sample_submission.csv`. Escreve:

| Ficheiro | Colunas | Para quê |
|---|---|---|
| `outputs/submission.csv` | `ID`, `repeat_purchase_90d` (label ou probabilidade, conforme `submission_output`) | Kaggle |
| `outputs/regression_predictions.csv` | `ID`, `repeat_purchase_90d`, `spend_next_90d` | entrega do ETAI (regressão) |

O `run_client` lê uma compra (de um ficheiro JSON, ex. `examples/purchase.json`, ou de argumentos `key=value`), junta os dados do cliente com `attach_customers` e imprime `repeat_probability`, `repeat_decision` e `expected_90d_spend`. Os campos em falta são imputados pelo pipeline.

## 6. Módulos

| Módulo | Papel | Usado por |
|---|---|---|
| `data.py` | caminhos do config; leitura dos CSV; join com `clientes.csv` | `train`, `predict`, `client` |
| `cleaning.py` | `strip` de texto e `validity_rules` (valores inválidos → NaN; não remove linhas) | `features`, `preprocessing`, `train` |
| `features.py` | lista de features (com verificação contra leakage) e `make_features` | `train`, `predict`, `preprocessing` |
| `preprocessing.py` | filtro de linhas vazias, passos sem estado (flags, rácio, datas, seleção) e o `ColumnTransformer` | `features`, `models`, `train`, notebook 02 |
| `models.py` | registo de modelos (`CLASSIFIERS`, `REGRESSORS`) e `make_pipeline` | `train`, `tuning` |
| `evaluate.py` | ordenação temporal, splitter da CV, tabela de métricas | `train`, `tuning` |
| `tuning.py` | pesquisa Optuna | `train` |
| `train.py` / `predict.py` / `client.py` | os três comandos | `main.py` |
