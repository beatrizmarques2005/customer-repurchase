# Problemas por resolver

Coisas detetadas enquanto se trabalhava noutra tarefa. Quando uma ficar resolvida, apagar a entrada.

## 1. O holdout da regressão foi usado para escolher modelos (2026-12-16)

- **Onde:** as 90 runs `regressor_*` em `results/reports/`.
- **Problema:** 66 dessas runs mostram o MAE do holdout. Se o holdout pesou na escolha do regressor final, esse valor deixa de ser uma estimativa honesta. O V15 não é o que tem o menor MAE médio na CV: tem 1,240 EUR, e a run `regressor_hist_gradient_boosting_20261216_100231` (`loss: absolute_error`) tem 1,212 EUR.
- **Solução:** explicar no notebook 04 o critério que levou ao V15 e dizer que o holdout foi consultado em várias rondas.

## 2. Demasiadas runs guardadas em `models/` (2026-12-16)

- **Onde:** `models/` e `results/reports/` (162 modelos e 265 relatórios, cerca de 118 MB, incluindo as de teste `teste-*`, `f1-*`, `full-*`).
- **Problema:** o zip e o repositório são avaliados pela organização; runs de teste sem explicação fazem ruído.
- **Solução:** apagar as runs que não são referidas nos notebooks (o `.joblib` e o `.json` juntos) e correr `python main.py history` para reconstruir as tabelas de comparação.

---

# Passos até à entrega

Os modelos principais atuais (`classifier_hgb_v98`, limiar 0,39, e `regressor_hgb_v15_depth1`), os notebooks 01 a 07, o `results/explain/` e os ficheiros de `outputs/`, atualizados a 2026-12-16, estão coerentes entre si. Os passos 1 a 5 estão feitos; faltam os passos 6 a 9. Se o regressor final mudar, repetir por esta ordem:

1. **Config:** pôr o modelo e os `params` do regressor escolhido em `regression.model` / `regression.params` e atualizar o comentário ao lado de `regression.model` (nome da run, MAE da CV e do holdout). Ver também o problema 1.
2. **Treinar o final:** `python main.py train --task regression --final`. O classificador e o `models/threshold.json` não mudam.
3. **Notebooks:** correr de novo o 04, o 05 e o 06 (o 03 só se o classificador mudar), e atualizar os textos "At the time of writing":
   - **04:** células 20 (CV), 24 (holdout), 40 (alvo em log vs. bruto) e 44 (combinação). **Na 44, confirmar que o `expected_value` continua a ganhar ao `hurdle`**; se não, mudar `regression.combine` e voltar ao passo 2.
   - **05:** nada a mudar no texto (a célula 14 só depende do classificador).
   - **06:** células 36 e 40 (importância global da regressão), 43 (exemplos de maior e menor gasto), 45 e 52 (o papel do `month` e a ablação) e 54 (discussão de negócio, pontos 2 e 3). As células da classificação (17 a 29) só mudam se o classificador mudar.
4. **Explicações da app:** `python main.py explain` (atualiza `results/explain/`, que a app usa).
5. **Previsões:** `python main.py predict`. O `outputs/submission.csv` só depende do classificador, por isso não deve mudar; o `outputs/regression_predictions.csv` muda.
6. **Limpeza:** problema 2 (apagar runs de teste e correr `python main.py history`).
7. **Teste final num clone limpo**, com Python 3.12 ou 3.13: criar o `venv`, `pip install -r requirements.txt` e correr todos os comandos do README. Os professores vão fazer exatamente isto.
8. **App online:** confirmar nas definições do Streamlit Cloud que a versão de Python é 3.12 ou 3.13 (com 3.11 o `requirements.txt` não instala).
9. **Entrega (22/12, 18h):** commit e push; submeter o `outputs/submission.csv` no Kaggle (tem de ser igual ao que o `predict` gera); criar o `GroupXX_ETAI_2627.zip`.
