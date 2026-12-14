# Classificação · Experiências para revisão

14 de dezembro de 2026 · A métrica principal é o F1 no holdout de 970 compras. A validação temporal mostra se os ganhos se mantêm noutros períodos.

| Branch | O que muda | Resultado |
|---|---|---|
| [`main`](https://github.com/beatrizmarques2005/customer-repurchase/tree/main) | Referência do grupo. | Melhor F1 no holdout **0,80507** (V45, HistGradientBoosting). |
| [`feat/pipeline-cache`](https://github.com/beatrizmarques2005/customer-repurchase/tree/feat/pipeline-cache) | Reutiliza o pré-processamento e a seleção de variáveis entre trials. | Classificação de 157,8 para 109,7 s (5 trials) e regressão de 83,3 para 56,2 s (3 trials). Mesmos scores e melhores parâmetros em ambos os testes locais. |
| [`experiments/customer-history`](https://github.com/beatrizmarques2005/customer-repurchase/tree/experiments/customer-history) | Acrescenta a taxa de recompra do cliente com janelas de 90 dias já completas e a tendência da frequência de compra. | Melhor F1 com histórico **0,80303** (V58, taxa de recompra). |
| [`experiments/soft-voting`](https://github.com/beatrizmarques2005/customer-repurchase/tree/experiments/soft-voting) | Combina probabilidades com pesos configuráveis e normalização por classificador. | Melhor F1 **0,79934** (V54, HistGradientBoosting + XGBoost). |
| [`experiments/threshold-tuning`](https://github.com/beatrizmarques2005/customer-repurchase/tree/experiments/threshold-tuning) | Escolhe o limiar em cada trial do Optuna. A opção `tuning.optimize_threshold` está desativada por defeito. | Melhor F1 **0,79837**. O ajuste conjunto venceu 13 de 15 comparações temporais e 2 de 5 no holdout. |

## Ajustar o limiar durante ou depois do tuning?

Na ronda 12, com cinco variantes de HistGradientBoosting, 30 trials por método e uma única seed, o ajuste conjunto elevou o F1 temporal médio de **0,72821 para 0,73430**. No holdout, a média passou de **0,79208 para 0,79214**, um empate prático.

A branch de tuning já inclui a cache e o histórico. Para rever cada alteração separadamente, consultar o [código do tuning](https://github.com/beatrizmarques2005/customer-repurchase/commit/ccba967) e a [configuração da pesquisa](https://github.com/beatrizmarques2005/customer-repurchase/commit/fc8caf2).
