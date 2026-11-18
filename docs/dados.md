# Dados

Fontes: `Guidelines.md` (secção III) e os ficheiros em `data/`. Os números foram verificados diretamente nos CSV.

## 1. Ficheiros

| Ficheiro | Linhas | Colunas | O que é |
|---|---|---|---|
| `train.csv` | 6 534 | 40 | Compras históricas, com os dois alvos |
| `test.csv` | 986 | 38 | Compras posteriores, mesmas colunas sem os alvos |
| `clientes.csv` | 1 143 | 13 | Atributos por cliente, ligados às compras por `customer_id` |
| `sample_submission.csv` | 986 | 2 | `ID`, `repeat_purchase_90d`. Baseline: prevê 1 (volta a comprar) em 75.2 % das linhas; F1 de 0.77941 no leaderboard público (Kaggle, 2026-10-18) |

Cada linha de treino/teste é uma **ocasião de compra** (um cliente num dia). Um cliente aparece várias vezes.

## 2. Colunas de `train.csv` / `test.csv`

Os grupos seguem o `Guidelines.md`. O enunciado não define as colunas `Total ...`, `Custo`, `N_ Detalhes` nem `invoice_count_current_purchase`; o significado indicado foi deduzido dos dados (ver 5.8).

| Grupo | Colunas | Descrição |
|---|---|---|
| Identificação | `ID`, `customer_id` | `ID`: linha do modelo e da submissão Kaggle. `customer_id`: chave para `clientes.csv` |
| Alvos (só treino) | `repeat_purchase_90d` | 1 se o cliente compra outra vez nos 90 dias seguintes, 0 caso contrário |
| | `spend_next_90d` | Gasto total (EUR) nas compras desses 90 dias. Nunca usar como feature |
| Data | `purchase_date` | Data anonimizada; a ordem e os intervalos temporais mantêm-se |
| Valores da compra atual | `Total a Pagar`, `Total Bruto`, `Total Liquido`, `Total Imp_`, `Total Portes`, `Total Desc_ Global`, `Total Desc_ Linha`, `Custo` | Totais, imposto, portes, descontos e custo da compra atual |
| Detalhes da compra atual | `N_ Detalhes`, `invoice_count_current_purchase` | Número de linhas de detalhe e número de faturas da compra |
| Categóricas da compra atual | `payment_type`, `salesperson`, `commercial_zone`, `transport_method`, `warehouse`, `document_series` | Pagamento, vendedor, zona, transporte, armazém, série do documento |
| Tempo histórico | `days_since_previous_purchase`, `customer_tenure_days`, `prior_purchase_count`, `prior_mean_gap_days`, `prior_std_gap_days` | Recência, antiguidade, nº de compras anteriores, média e desvio dos intervalos entre compras |
| Valor histórico | `prior_total_spend`, `prior_mean_purchase_value`, `prior_std_purchase_value`, `prior_min_purchase_value`, `prior_max_purchase_value` | Gasto anterior total e estatísticas do valor das compras anteriores |
| Frequência em janelas | `purchase_count_30d`, `_90d`, `_180d`, `_365d` | Nº de compras nos 30, 90, 180 e 365 dias anteriores |
| Gasto em janelas | `spend_30d`, `spend_90d`, `spend_180d`, `spend_365d` | Gasto nos mesmos períodos |
| Ruído | `random_noise` | Campo numérico a avaliar quanto a utilidade (ver 5.3) |

Regra do enunciado: as features têm de ser calculáveis no momento da compra, e cada linha de teste só pode usar essa linha, o treino e `clientes.csv`.

## 3. Colunas de `clientes.csv`

| Coluna | Descrição | Em branco |
|---|---|---|
| `customer_id` | Chave; 1 143 valores únicos | 0 |
| `country_or_region` | País/região (11 valores; 94 % no `CT10`) | 0 |
| `commercial_region` | Região comercial (37 valores) | 114 (10.0 %) |
| `island` | Ilha (10 valores) | 578 (50.6 %) |
| `municipality` | Município (183 valores) | 159 (13.9 %) |
| `city` | Cidade (417 valores) | 546 (47.8 %) |
| `postal_area` | Prefixo do código postal (271 valores) | 71 (6.2 %) |
| `postal_code` | Código postal (828 valores) | 170 (14.9 %) |
| `street` | Rua (511 valores) | 598 (52.3 %) |
| `address` | Morada (1 120 valores) | 6 (0.5 %) |
| `customer_type` | Tipo de cliente | **1 143 (100 %)** |
| `company_name` | Nome da empresa (1 141 valores únicos) | 0 |
| `customer_since_year` | Ano de entrada (2015 a 2026) | 0 |

Os rótulos de localização são códigos com nomes decorativos (ex. `Region RG17: We Will See Later`); segundo a descrição da competição, os códigos não medem distância.

## 4. Pré-visualização

### 4.1 `train.csv`

Três linhas, colunas selecionadas:

| ID | customer_id | purchase_date | Total a Pagar | Total Liquido | Custo | N_ Detalhes | days_since_previous_purchase | prior_purchase_count | spend_90d | repeat_purchase_90d | spend_next_90d |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000000 | 660784 | 2024-10-29 | 558.11 | 453.75 | 153.10 | 4 | 79 | 2 | 349.49 | 1 | 359.04 |
| 10000001 | 189146 | 2017-07-08 | 978.80 | 795.77 | 472.94 | 32 | 244 | 5 | 0.00 | 1 | 592.71 |
| 10000002 | 103940 | 2019-03-19 | 10.33 | 8.40 | 6.10 | 1 | 9 | 90 | 1 928.55 | 1 | 423.72 |

Resumo numérico (6 469 linhas com dados, ver 5.1):

| Coluna | Média | Mediana | Mín | Máx |
|---|---|---|---|---|
| `Total a Pagar` | 925.56 | 476.74 | 0.93 | 22 297 |
| `Custo` | 328.17 | 152.54 | 0 | 7 427 |
| `N_ Detalhes` | 21.5 | 11 | 1 | 423 |
| `days_since_previous_purchase` | 101.5 | 57 | **-4** | 3 199 |
| `customer_tenure_days` | 1 111 | 918 | 0 | 3 506 |
| `prior_purchase_count` | 23.5 | 11 | 0 | 276 |
| `spend_365d` | **2 396 535** | 2 427 | **-159 115** | **1 000 000 000** |
| `spend_next_90d` (3 425 valores) | 1 921.5 | 985.7 | 1.27 | 25 654 |

Os extremos de `spend_365d` e o mínimo de `days_since_previous_purchase` vêm dos valores inválidos descritos em 5.4.

### 4.2 `clientes.csv`

As três primeiras linhas. Os valores de texto estão abreviados ao código (ex. `Region RG37: We Will See Later` aparece como `RG37`) e `—` é uma célula em branco:

| customer_id | country_or_region | commercial_region | island | municipality | city | postal_area | postal_code | street | address | customer_type | company_name | customer_since_year |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 842570 | CT11 | RG37 | — | — | CY417 | — | PC828 | — | AD1120 | — | Ltd 150 | 2018 |
| 770941 | CT9 | — | — | — | — | — | PC56 | — | AD62 | — | Ltd 1064 | 2021 |
| 827053 | CT10 | RG17 | IS2 | MU14 | — | PA271 | PC827 | ST170 | AD449 | — | Ltd 113 | 2016 |

Valor mais frequente de cada coluna de texto (1 143 linhas; as percentagens contam também as linhas em branco):

| Coluna | Valor mais frequente | Linhas | % |
|---|---|---|---|
| `country_or_region` | `CT10` | 1 079 | 94.4 |
| `commercial_region` | `RG17` | 519 | 45.4 |
| `island` | `IS7` | 133 | 11.6 |
| `municipality` | `MU1` | 58 | 5.1 |
| `city` | `CY194` | 14 | 1.2 |
| `postal_area` | `PA259` | 57 | 5.0 |
| `postal_code` | `PC545` | 6 | 0.5 |
| `street` | `ST192` | 5 | 0.4 |
| `address` | `AD489` | 3 | 0.3 |
| `company_name` | `Ltd 384` (2 clientes; os restantes são únicos) | 2 | 0.2 |
| `customer_type` | sem valores | 0 | 0 |

`customer_since_year`: média 2017.0, mediana 2015, mínimo 2015, máximo 2026. `customer_id` é um identificador (mín 103 940, máx 998 870).

## 5. O que se vê nos dados

### 5.1 Estrutura

- **65 linhas de treino vazias:** só têm `ID`, `customer_id` e `repeat_purchase_90d` (32 com alvo 0, 33 com alvo 1); `purchase_date` também está em branco. O teste não tem linhas assim. Sem elas, o treino tem 6 469 linhas; as contagens abaixo que dizem "6 469" referem-se a essas.
- **Sem duplicados:** nenhum `ID` repetido, nenhuma linha repetida (excluindo o `ID`), nenhum `customer_id` repetido em `clientes.csv`.
- **Cobertura:** 100 % das linhas de treino e teste têm `customer_id` presente em `clientes.csv`.
- **Tipos:** `purchase_date` vem como texto. As colunas de contagem (`N_ Detalhes`, `invoice_count_current_purchase`, `customer_tenure_days`, `prior_purchase_count`, `purchase_count_*`) vêm como `float` mas só têm valores inteiros.

### 5.2 Split temporal e clientes

- Treino de **2015-07-11 a 2025-02-15**; teste de **2025-05-24 a 2026-10-06**. O teste é posterior ao treino.
- Treino: 610 clientes (média 10.7 compras por cliente, mediana 4, máximo 277). Teste: 206 clientes.
- 94.5 % das linhas de teste são de clientes que já estão no treino. 22 clientes aparecem só no teste (54 linhas).

### 5.3 Alvos e `random_noise`

- `repeat_purchase_90d` (6 469 linhas): 3 621 uns (56.0 %) e 2 848 zeros (44.0 %).
- `spend_next_90d`: 3 425 valores preenchidos, todos positivos (mín 1.27). Os restantes 3 044 são null.
  - Os 2 848 casos com alvo 0 têm gasto null (não zero).
  - **196 linhas têm alvo 1 e gasto null.** Pesam mais nos anos finais: 2025 tem 24 de 78 linhas (31 %), 2024 tem 53 de 757 (7 %), 2015 tem 30 de 335 (9 %), e 2016 a 2023 entre 0.7 % e 2.7 %. 54 estão nos últimos 90 dias do treino.
  - `random_noise`: média -0.02, desvio 1.00, correlação de Pearson com `repeat_purchase_90d` de **-0.012** e de **0.0023** com `spend_next_90d`.

### 5.4 Valores inválidos

| Coluna | Valor inválido | Treino | Teste |
|---|---|---|---|
| `prior_mean_purchase_value` | negativos + `1e9` | 16 + 16 | 2 + 2 |
| `spend_365d` | negativos + `1e9` | 15 + 15 | 2 + 2 |
| `days_since_previous_purchase` | `-4` | 16 | 2 |
| `prior_mean_gap_days` | `-4` | 16 | 2 |

O `1e9` (1 000 000 000) parece um valor sentinela. O valor válido mais alto é 72 937 em `prior_mean_purchase_value` e 522 933 em `spend_365d` (treino).

Nas colunas de texto não há strings com espaços nas pontas nem strings vazias.

### 5.5 Valores em falta (6 469 linhas de treino)

| Coluna | Nulls |
|---|---|
| `payment_type`, `warehouse` | 195 cada |
| `salesperson` | 194 |
| `transport_method` | 196 |
| `spend_365d` | 195 (+30 se os inválidos forem postos a null) |
| `days_since_previous_purchase` | 796 |
| `prior_min_purchase_value`, `prior_max_purchase_value` | 603 |
| `prior_mean_purchase_value` | 797 |
| `prior_std_purchase_value` | 1 048 |
| `prior_mean_gap_days` | 1 243 |
| `prior_std_gap_days` | 1 413 |

**`days_since_previous_purchase` (796 nulls), dois tipos:**
- **603** são primeiras compras reais (`prior_purchase_count == 0`): não há compra anterior. Todas têm `prior_min` e `prior_max` null.
- **193** têm `prior_purchase_count > 0` mas a recência em branco. Não existe nenhuma linha com recência preenchida e `prior_purchase_count == 0`.
- Há mais nulls fora deste padrão: 189 de `prior_mean_purchase_value` com recência preenchida, e 25 de `spend_365d` dentro do grupo com recência null.
- O teste tem o mesmo padrão: 52 nulls de recência, 22 primeiras compras (`prior_purchase_count == 0`).

### 5.6 Variáveis categóricas (6 469 linhas de treino)

| Coluna | Valores | Observação |
|---|---|---|
| `commercial_zone` | 5 | 96.8 % na zona 4 |
| `warehouse` | 2 | 96.7 % no armazém 1 |
| `salesperson` | 9 | Vendedor 1: 4 054 linhas (62.7 %) |
| `payment_type` | 9 | Pagamento 7: 4 565 linhas (70.6 %) |
| `transport_method` | 80 | Mais frequente (72): 1 119 linhas |
| `document_series` | 3 | A única repartida de forma equilibrada (2 738 / 1 903 / 1 828) |

O teste tem categorias que não aparecem no treino: `payment_type` (1, 5, 6), `commercial_zone` (1, 5), `transport_method` (54, 65) e `warehouse` (armazém 2).

### 5.7 `clientes.csv`

- **`customer_type` está 100 % vazio.**
- **`customer_since_year = 2015` tem 664 clientes (58 %)**, mas só 36 % têm compras (no treino ou no teste). Nos outros anos, 58 % a 94 % têm compras.
- **511 clientes não aparecem** no treino nem no teste; 632 aparecem em pelo menos um.
- **`company_name` repetido em 2 pares** (4 clientes):
  - `Ltd 384`: clientes 255774 e 714679, mesma morada, código postal e região, anos de entrada diferentes (2021 e 2017); 3 e 18 compras no treino, nenhuma no teste.
  - `Ltd 664`: clientes 652673 e 821383, mesmo código postal mas moradas diferentes, sem compras. O 821383 tem a região em branco.
- **Localização incompleta:** `island`, `city` e `street` têm cerca de metade em branco. `city` tem 417 valores (360 com um só cliente) e `street` 511 (485 com um só cliente).

### 5.8 Valores monetários da compra atual (deduzidos dos dados)

Relações exatas em 6 469 linhas (tolerância de 2 cêntimos):

- `Total Liquido` = `Total Bruto` − `Total Desc_ Linha` − `Total Desc_ Global` (100 % das linhas).
- `Total a Pagar` = `Total Liquido` + `Total Imp_` (100 % das linhas). Somando também `Total Portes`, só 83.7 % batem.
- `Total Imp_` é 23 % do líquido em 5 641 linhas, 13 % em 221, 6 % em 55 e 0 % em 213. As restantes 339 têm outras taxas (as mais frequentes: 22 % em 115 linhas, 21 % em 50).
- `Custo` (provável custo da mercadoria) é em mediana 50 % do `Total Liquido`; só 0.6 % das compras têm custo acima do líquido.
- `N_ Detalhes` (provável nº de linhas de artigos) tem correlação 0.62 com `Total Bruto`. `invoice_count_current_purchase` vale 1 em 94.5 % das compras e nunca excede `N_ Detalhes`.
- **Zeros:** `Total Desc_ Linha` é 0 em 38 % das compras, `Total Portes` em 84 %, `Total Desc_ Global` em 98 %.
- **Redundância:** `Total a Pagar`, `Total Liquido`, `Total Bruto` e `Total Imp_` têm correlações entre si de 0.81 a 1.00.
- **Associação com o alvo (treino todo, sem respeitar a cronologia):** a taxa de `repeat_purchase_90d` é 63 % nas compras com `Total Desc_ Linha` > 0 e 45 % nas sem desconto de linha.
