# Problemas por resolver

Coisas detetadas enquanto se trabalhava noutra tarefa. Quando uma ficar resolvida, apagar a entrada.

## 1. O `TargetEncoder` não usa a seed (2026-12-15)

- **Onde:** `_encoder`, em `src/preprocessing.py`.
- **Problema:** `TargetEncoder(target_type="auto")` não recebe `random_state`. Com `preprocessing.encoder: target`, dois treinos iguais podem dar resultados diferentes.
- **Impacto atual:** nenhum, porque o `config.yaml` usa `onehot`.
- **Solução:** passar `config["seed"]` a `_encoder` e usá-la em `TargetEncoder(target_type="auto", random_state=seed)`.

## 2. O `config.yaml` e os notebooks 03 a 05 não correspondem aos modelos finais (2026-12-15)

- **Onde:** `classification` e `regression` no `config.yaml`; notebooks 03, 04 e 05.
- **Problema:** os modelos finais (`gradient_boosting` e `hist_gradient_boosting`, 14/12) foram afinados com Optuna, mas os `params` deles no `config.yaml` são genéricos e os comentários ao lado descrevem os modelos de 11/12. Os resultados guardados nos notebooks também são de modelos anteriores.
- **Impacto:** o notebook 05 para na secção 6.1, que exige modelos sem tuning. Correr antes o 03 e o 04 **substitui os modelos finais** por versões sem tuning.
- **Solução:** depois de fechar os modelos finais, copiar os `best_params` do `results/run_report.json` para o `config.yaml`, atualizar os comentários e só então correr o 03, o 04 e o 05, por esta ordem.
