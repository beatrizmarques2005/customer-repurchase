# Problemas por resolver

Coisas detetadas enquanto se trabalhava noutra tarefa. Quando uma ficar resolvida, apagar a entrada.

## 1. O `TargetEncoder` não usa a seed (2026-12-15)

- **Onde:** `_encoder`, em `src/preprocessing.py`.
- **Problema:** `TargetEncoder(target_type="auto")` não recebe `random_state`. Com `preprocessing.encoder: target`, dois treinos iguais podem dar resultados diferentes.
- **Impacto atual:** nenhum, porque o `config.yaml` usa `onehot`.
- **Solução:** passar `config["seed"]` a `_encoder` e usá-la em `TargetEncoder(target_type="auto", random_state=seed)`.

## 2. O `config.yaml` não corresponde ao regressor final (2026-12-15, revisto a 2026-12-16)

- **Onde:** `regression.params.hist_gradient_boosting` e os comentários de `classification.model` / `regression.model` no `config.yaml`.
- **Problema:** o regressor final (`regressor_hist_gradient_boosting_20261214_191513`, afinado com Optuna) tem `max_iter 31, max_leaf_nodes 15, min_samples_leaf 41, ...`, mas o `config.yaml` tem os parâmetros de uma run posterior (`max_iter 28, max_leaf_nodes 7, ...`). O classificador final já corresponde. Os comentários ao lado ainda falam da run de 11/12.
- **Impacto:** `train` sem `--tune` e os notebooks 03/04 (`RUN_TUNING = False`) treinam um regressor diferente do final. Os notebooks já não substituem os modelos finais por omissão (`FINAL = False`, como `train` sem `--final`), e o 05 já não exige modelos sem tuning.
- **Solução:** decidir que regressor fica como final e pôr os `params` dele no `config.yaml` (os `best_params` estão em `results/run_report.json`). Depois, correr de novo os notebooks 03 a 06 e atualizar os números "at the time of writing".

## 3. O `explain` corta o holdout da regressão de forma diferente do `train` (2026-12-16)

- **Onde:** `run_explain`, em `src/explain.py` (e o notebook 06, que o segue).
- **Problema:** o `explain` calcula o holdout sobre **todas** as compras e só depois filtra as que voltaram. O `train` (`task_data`) calcula-o sobre as compras elegíveis de cada tarefa. Na classificação dá o mesmo (o alvo não tem vazios); na regressão a data de corte é diferente, por isso as linhas explicadas não são exatamente as de desenvolvimento do regressor.
- **Impacto:** pequeno; só muda que compras entram nos gráficos e na permutation importance da regressão.
- **Solução:** em `run_explain`, obter as linhas de cada tarefa com `task_data` e usar `x[dev]`, como no `train`; depois ajustar o notebook 06 da mesma forma.
