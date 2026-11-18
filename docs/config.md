# `config.yaml`

O que controla cada secção, que código a lê e porque tem os valores atuais. O `config.yaml` é a fonte de verdade: se este doc divergir, manda o ficheiro. Valores lidos em 2026-11-18.

## `paths`

Nomes dos ficheiros e pastas. Lido por `data.path`.

- `train`, `test`, `clientes` e `sample_submission` ficam dentro de `data_dir` (`data/`).
- `models_dir`, `outputs_dir` e `results_dir` ficam na raiz do projeto e são criadas se não existirem.

## `seed`

`42`. Usada como `random_state` nos modelos estocásticos (`models.make_pipeline`), nos k-fold com shuffle (`evaluate.splitter`) e no sampler do Optuna (`tuning.tune`). Com a mesma seed, o mesmo treino dá os mesmos resultados.

## `columns`

Nomes das colunas com papel especial: `id`, `customer_id`, `date` (`purchase_date`), `classification_target` e `regression_target`. Nenhuma pode ser feature: o `features.feature_columns` dá erro se alguma aparecer nas listas de features (proteção contra leakage).

## `clientes`

`keep`: colunas do `clientes.csv` juntadas a cada compra (`data.attach_customers`). Hoje são `commercial_region`, `island` e `customer_since_year`. O `customer_type` ficou de fora porque está sempre vazio ([`dados.md`](dados.md), 5.7).

## `cleaning`

Regras fixas, que não aprendem nada dos dados. Aplicadas por `cleaning.clean` ao treino e ao teste.

| Chave | Valor | Efeito |
|---|---|---|
| `strip_strings` | `True` | tira espaços em texto; string vazia → missing |
| `drop_empty_training_rows` | `True` | `clean_training_rows` remove as 65 linhas de treino sem dados (só no treino) |
| `validity_rules` | `{coluna: {min, max}}` | valores fora dos limites → NaN, a linha mantém-se |

As regras atuais tratam o sentinela `1e9` e os negativos em `prior_mean_purchase_value` e `spend_365d`, e os negativos impossíveis em `days_since_previous_purchase` e `prior_mean_gap_days` ([`dados.md`](dados.md), 5.4).

## `features`

Que colunas entram no modelo. Lido por `features.feature_columns` e `preprocessing.select_and_type`.

| Chave | Conteúdo |
|---|---|
| `numeric` | 27 colunas originais + 3 criadas: `is_first_purchase`, `is_2015_cohort`, `custo_ratio` |
| `date_features` | `month`, `day_of_week`, extraídos de `purchase_date` e tratados como numéricos |
| `categorical` | 8 colunas, entre elas `commercial_region` e `island`, que vêm do `clientes.csv` |
| `drop` | colunas que nunca são features: IDs, data, alvos, `random_noise` |
| `redundant` | `Total a Pagar` e `Total Liquido`. Ficam disponíveis para calcular `custo_ratio` (e o proxy da regressão) e são removidas antes do modelo |

Para acrescentar uma feature: se já existir no CSV, basta pô-la em `numeric` ou `categorical`; se for criada, tem de ser calculada em `preprocessing.engineer_features` e depois listada aqui. Tem de ser calculável no momento da compra.

## `preprocessing`

O `ColumnTransformer` ajustado dentro de cada fold (`preprocessing.make_preprocessor`).

| Chave | Valor | Efeito |
|---|---|---|
| `numeric_imputer` | `median` | estratégia do `SimpleImputer` nas numéricas |
| `add_missing_indicator` | `True` | acrescenta uma coluna 0/1 por cada numérica com missing |
| `categorical_imputer` | `Missing` | missing nas categóricas → categoria `"Missing"` |
| `encoder` | `onehot` | `onehot`, `ordinal` ou `target` |
| `onehot_min_frequency` | `10` | categorias com menos de 10 ocorrências juntam-se numa coluna "infrequent" |
| `rare_min_frequency` | `10` | o mesmo, para `ordinal`/`target` (não se aplica com `onehot`) |
| `scaler` | `None` | `None`, `standard` ou `robust` |
| `log1p`, `log1p_columns` | `False`, lista | se `True`, aplica `log1p` às colunas assimétricas da lista |

Com `HistGradientBoosting` (modelo baseado em árvores) o scaler e o `log1p` não mudam as divisões das árvores, por isso faz sentido estarem desligados. Passam a importar com modelos lineares ou KNN.

## `cv`

Lido por `evaluate.splitter` e `evaluate.evaluate`.

| Chave | Valor | Efeito |
|---|---|---|
| `strategy` | `time` | `TimeSeriesSplit` sobre as linhas ordenadas por data (`stratified` = k-fold baralhado) |
| `n_splits` | `3` | número de folds |
| `gap` | `200` | linhas deixadas de fora entre o treino e a validação de cada fold |
| `classification_scoring` | `roc_auc, f1, accuracy` | métricas reportadas; a **primeira** é a que o tuning otimiza |
| `regression_scoring` | `neg_mean_absolute_error, neg_root_mean_squared_error, r2` | idem; os `neg_` são reportados como erros positivos |

A CV é temporal porque as linhas de teste são posteriores às de treino e o mesmo cliente aparece várias vezes. O `gap` serve para que o alvo a 90 dias das últimas compras de treino não se sobreponha ao período de validação. Atenção: o `gap` conta **linhas**, não dias.

## `classification` e `regression`

A mesma estrutura nas duas tarefas. Lido por `models.make_pipeline` e `tuning.tune`.

| Chave | Efeito |
|---|---|
| `model` | nome no registo de `models.py` (`CLASSIFIERS` / `REGRESSORS`); hoje `hist_gradient_boosting` nas duas |
| `params` | hiperparâmetros fixos passados ao modelo |
| `n_trials` | número de tentativas do Optuna (só com `--tune`) |
| `search_space` | `{parâmetro: {type, low, high, log}}` ou `{type: categorical, choices}`. As chaves têm o prefixo `model__` porque o modelo é o passo `model` do `Pipeline` |

Só em `regression`: `observed_future_90d_proxy_if_missing`, `proxy_purchase_amount_column` e `proxy_horizon_days` configuram o alvo substituto que o `train.py` constrói **se** `spend_next_90d` não existir. Como a coluna existe, hoje não têm efeito.

## `threshold` e `submission_output`

- `threshold` (`0.5`): probabilidade a partir da qual o classificador diz "volta" (`predict.infer`). Também decide em que linhas o gasto é previsto.
- `submission_output` (`label`): o `submission.csv` leva a decisão 0/1 (`label`) ou a probabilidade (`probability`). O Kaggle avalia F1, por isso tem de ser `label`.
