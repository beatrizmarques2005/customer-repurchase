# Problemas por resolver

Coisas detetadas enquanto se trabalhava noutra tarefa. Quando uma ficar resolvida, apagar a entrada.

## 1. Os parâmetros do regressor estão fora do espaço de pesquisa (2026-12-16)

- **Onde:** `regression.params.hist_gradient_boosting` e `tuning.search_spaces.regression.hist_gradient_boosting` no `config.yaml`.
- **Problema:** o regressor atual usa `max_leaf_nodes: 4`, mas o espaço de pesquisa começa em `low: 8`. O `train --tune` nunca conseguiria escolher estes parâmetros.
- **Impacto:** nenhum nos resultados, mas é uma pergunta provável na defesa ("de onde vêm estes valores?").
- **Solução:** depois de escolher o regressor final, ou alargar o espaço (`low: 4`), ou explicar no notebook 04 que os parâmetros foram escolhidos à mão a partir das runs.

## 2. O holdout da regressão foi usado para escolher modelos (2026-12-16)

- **Onde:** as cerca de 40 runs `regressor_*` de 14 a 16/12 em `results/reports/`.
- **Problema:** todas as runs mostram o MAE do holdout. Se o regressor final for escolhido por ter o melhor holdout, esse valor deixa de ser uma estimativa honesta (o holdout passa a fazer parte da escolha).
- **Solução:** escolher o regressor final pelo **MAE médio da CV** (`cv.regression.selection_metric`) e usar o holdout só para o reportar. Se não for possível, dizê-lo no notebook 04.

## 3. Demasiadas runs guardadas em `models/` (2026-12-16)

- **Onde:** `models/` e `results/reports/` (cerca de 120 runs, 32 MB, incluindo as de teste `teste-*`, `f1-*`, `full-*`).
- **Problema:** o zip e o repositório são avaliados pela organização; runs de teste sem explicação fazem ruído.
- **Solução:** depois de escolher os modelos finais, apagar as runs que não são referidas nos notebooks (o `.joblib` e o `.json` juntos) e correr `python main.py history` para reconstruir as tabelas de comparação.

## 4. Pistas para a escolha do regressor (2026-12-16)

- **Random forest:** no notebook 04 (8.2), o `random_forest` com os `params` do `config.yaml` tem **MAE na CV de 1,249**, melhor que o `hist_gradient_boosting` atual (1,272), e MAE no holdout de 1,165 (contra 1,174). Vale a pena incluí-lo na comparação final.
- **Perda:** o regressor treina com `squared_error`, mas é escolhido pelo MAE e o alvo é muito assimétrico (mediana 986 EUR, média 1,922 EUR). Experimentar `loss: absolute_error` (HGB) ou `huber` (GB).
- **Previsões dos maiores clientes:** o regressor atual subestima as maiores contas (a maior previsão é 10,352 EUR para 24,565 reais; notebook 06, 4.2).

## 5. O classificador perdeu F1 desde o tuning (2026-12-16, opcional)

- **Onde:** `classification.params.gradient_boosting` (vêm da run `classifier_gradient_boosting_20261214_175126`).
- **Problema:** com os mesmos parâmetros, essa run tinha F1 na CV de **0.745**; hoje dá **0.737**. As features mudaram depois do tuning (novas features a 16/12), por isso os parâmetros podem já não ser os melhores.
- **Solução, se houver tempo:** `python main.py train --task classification --tune` e comparar. Se o classificador mudar, também mudam o threshold e o `submission.csv`: repetir o notebook 03 e os passos 3 a 9 abaixo.

---

# A fazer quando todos os modelos de regressão estiverem corridos

Os modelos principais atuais (`regressor_hist_gradient_boosting_20261216_112114` e `classifier_gradient_boosting_20261216_112114`) e os notebooks 03 a 06, executados a 2026-12-16, estão coerentes entre si. Se o regressor final mudar, repetir por esta ordem:

1. **Config:** pôr o modelo e os `params` do regressor escolhido em `regression.model` / `regression.params` e atualizar o comentário ao lado de `regression.model` (nome da run, MAE da CV e do holdout). Ver também os problemas 1 e 2.
2. **Treinar o final:** `python main.py train --task regression --final`. O classificador e o `models/threshold.json` não mudam.
3. **Notebooks:** correr de novo o 04, o 05 e o 06 (o 03 só se o classificador mudar), e atualizar os textos "At the time of writing":
   - **04:** células 20 (CV), 24 (holdout), 40 (alvo em log vs. bruto) e 44 (combinação). **Na 44, confirmar que o `expected_value` continua a ganhar ao `hurdle`**; se não, mudar `regression.combine` e voltar ao passo 2.
   - **05:** nada a mudar no texto (a célula 14 só depende do classificador).
   - **06:** células 36 e 40 (importância global da regressão), 43 (exemplos de maior e menor gasto), 45 e 52 (o papel do `month` e a ablação) e 54 (discussão de negócio, pontos 2 e 3). As células da classificação (17 a 29) só mudam se o classificador mudar.
4. **Explicações da app:** `python main.py explain` (atualiza `results/explain/`, que a app usa).
5. **Previsões:** `python main.py predict`. O `outputs/submission.csv` só depende do classificador, por isso não deve mudar; o `outputs/regression_predictions.csv` muda.
6. **Limpeza:** problema 3 (apagar runs de teste e correr `python main.py history`).
7. **Teste final num clone limpo**, com Python 3.12 ou 3.13: criar o `venv`, `pip install -r requirements.txt` e correr todos os comandos do README. Os professores vão fazer exatamente isto.
8. **App online:** confirmar nas definições do Streamlit Cloud que a versão de Python é 3.12 ou 3.13 (com 3.11 o `requirements.txt` não instala).
9. **Entrega (22/12, 18h):** commit e push; submeter o `outputs/submission.csv` no Kaggle (tem de ser igual ao que o `predict` gera); criar o `GroupXX_ETAI_2627.zip`.
