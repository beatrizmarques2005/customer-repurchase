# Customer Repurchase Prediction

Exploratory Topics of AI · Data Science Degree · NOVA IMS

Given a customer's purchase, we predict whether they buy again within 90 days ([Kaggle competition](https://www.kaggle.com/competitions/customer-repurchase-prediction)) and how much they are expected to spend in that period.

## ⚙️ Setup

Requires Python 3.12 or later (tested with 3.13).

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**Windows (cmd)**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

## ▶️ Usage

Every choice (paths, cleaning rules, features, preprocessing, CV, models, search spaces, threshold) is in `config.yaml`. Run the commands in this order from the repository root:

| Command | What it does |
|---|---|
| `python main.py compare --task all` | Cross-validates every candidate model, tunes the best `tuning.top_k` and adds its rows to `results/<task>_model_comparison.csv`, the history of every `train` and `compare` run (slow; used to choose `<task>.model`) |
| `python main.py train --task all --final` | Trains the classifier and the regressor (returning customers only) and makes them the main models in `models/`, used by `predict`, `client`, `explain` and the app |
| `python main.py train --task all --final --tune` | Same, with Optuna tuning before the final fit |
| `python main.py predict` | Writes `outputs/submission.csv` (Kaggle) and `outputs/regression_predictions.csv` (predicted returners) |
| `python main.py client --input examples/purchase.json` | Scores one purchase: repeat probability, decision and expected 90-day spend |
| `python main.py client customer_id=258332 purchase_date=2025-03-01 "Total Bruto=300" "Total Liquido=280" "Total a Pagar=344"` | Returning customer: the purchase history is rebuilt from `train.csv` |
| `python main.py client customer_id=999999 purchase_date=2025-03-01 "Total Bruto=300"` | New customer (first purchase) |
| `python main.py history` | Rebuilds `results/<task>_model_comparison.csv` from the saved reports, without training |
| `python main.py explain` | SHAP plots, SHAP importances and permutation importances of both models in `results/explain/` |
| `streamlit run app/app.py` | Runs the app locally (needs the trained models) |

`--task` also accepts `classification` or `regression`. With `--final`, training writes the CV and holdout scores of the main models to `results/<task>_cv.csv` and a summary to `results/run_report.json`.

The spend is predicted only for purchases the classifier says will return (0 otherwise). With `regression.combine: expected_value` it is the probability of returning times the spend predicted for a returning customer.

> 🖥️ **App:** the commercial-team interface is online at https://customer-repurchase.streamlit.app/
>
> ⚠️ **AI disclaimer:** the app was developed with the help of generative AI tools. Its predictions, explanations and recommended actions come from machine-learning models trained on historical data: they are estimates that can be wrong and should support, not replace, the commercial team's judgment.

### Cache

`train` and `compare` keep the fitted preprocessing and feature selection of each fold in `.cache/pipeline/`, so they are computed once and reused by the next trials, stages and commands. The results are the same, only faster (notebook 07). Editing any file in `src/` starts a new cache. The `seconds` of a run depend on what was already cached, so compare times only with the cache off. Set `cache.enabled: False` in `config.yaml` to turn it off, and delete the folder after changing the library versions or the data files.

### Customer history features

`src/history.py` can add 18 features that compare each purchase with the customer's earlier ones in `train.csv`. The main classifier uses one of them, `customer_repeat_rate` (the *Return* group). The other 17 are **off by default**, and the main regressor uses none.

| Group | What the features describe |
|---|---|
| Return | Share of the earlier purchases that were followed by another within 90 days |
| Purchase cycle | The customer's typical gap between purchases, how regular it is and how the current gap compares |
| Value | This purchase against the customer's usual value |
| Discount | This discount against the customer's usual discount |
| Habits | How unusual the salesperson, payment type and transport method are for the customer |

To try the others, uncomment them in `customer_history.features` in `config.yaml`, set `customer_history.tasks` to `[classification]`, `[regression]` or both, and run `train`. The list of features and their options are in the same section.

- **No leakage:** a purchase only sees purchases from earlier dates, up to the last date of the training fold, and an earlier purchase counts as a return or not only after its 90 days have passed. Test rows never see each other. This needs `cv.strategy: time`; any other strategy is an error.
- **Test set:** the history stops at the end of `train.csv`, so it does not include the purchases a customer made after that.
- **Missing values:** features that cannot be computed (such as the typical gap of a new customer) get the median. `impute: False` keeps them empty, which only works with `decision_tree`, `random_forest`, `hist_gradient_boosting` or `xgboost`, and with `selection.enabled: False`.

### Saving and comparing runs

Every `train` saves its model and a report with the same name, without touching the main models:

| Command | Saves |
|---|---|
| `python main.py train --task classification` | `models/classifier_<algorithm>_<date>_<time>.joblib` and `results/reports/classifier_<algorithm>_<date>_<time>.json` |
| `python main.py train --task classification --name xgboost-tuned` | `models/classifier_xgboost-tuned.joblib` and `results/reports/classifier_xgboost-tuned.json` |

The report holds the algorithm, the parameters really used, the decision threshold, the CV and holdout scores, the commit and the whole `config.yaml`. Names use only letters, digits, `-` and `_`, and an existing name is an error. Only `--final` replaces the main models (it can be combined with `--name`).

`results/<task>_model_comparison.csv` has one row per run, oldest first, with the same scores as the *Model history* page of the app. Each metric has four columns:

| Column | Meaning |
|---|---|
| `r2` | Mean validation score across the CV folds |
| `r2_train` | Mean train score across the CV folds |
| `r2_gap` | Train minus validation (for errors, validation minus train): the larger it is, the more the model overfits |
| `r2_holdout` | Score on the holdout (empty for `compare` runs, which never use it) |

The `train` rows are read from the reports each time, so deleting a report also removes its row. If a Git merge leaves a conflict in this file, run `python main.py history` to rebuild it.

Some earlier experiments were recovered with their **results only**: the report has `"model_status": "results_only"` and there is no `.joblib`, so `predict` cannot use them. The *Model history* page marks them as *Results only* and shows where the scores come from. Values that were not recorded are empty, and runs without a date are at the top of the CSV.

`predict` alone uses the main models. To predict with a saved run instead, give the name used in `train` (without the `classifier_` / `regressor_` prefix):

| Command | Writes |
|---|---|
| `python main.py predict --classifier xgboost-tuned` | `outputs/submission_xgboost-tuned.csv` |
| `python main.py predict --regressor rf-base` | `outputs/regression_predictions_rf-base.csv`, with the main classifier |
| `python main.py predict --classifier xgboost-tuned --regressor rf-base` | `outputs/submission_xgboost-tuned.csv` and `outputs/regression_predictions_rf-base_with_xgboost-tuned.csv` |

A saved run is predicted with the config and threshold stored in its report, so later changes to `config.yaml` don't affect it; keep the model and the report with the same name (rename both). `client`, `explain` and the app always use the main models. Saved runs show up in `git status`: commit only the ones worth sharing.

## 📓 Notebooks

| Notebook | Content |
|---|---|
| `01_data_exploration_and_cleaning` | Data exploration, quality issues and cleaning decisions |
| `02_features_and_preprocessing` | Feature engineering, preprocessing steps, outliers, encoders and the temporal folds |
| `03_classification_pipeline` | Classification training step by step: CV, threshold, holdout |
| `04_regression_pipeline` | Regression training step by step, target transformation, coherence with the classifier |
| `05_prediction_and_client` | Test predictions, client and a check against the terminal pipeline |
| `06_explainability` | SHAP for both models, `month` ablation and business discussion |
| `07_pipeline_cache` | Time saved by the pipeline cache, with the same results |

Notebooks 05 and 06 use the main models in `models/`. Notebooks 03 and 04 replace them only with `FINAL = True`; by default they save a separate run.

The classification pipeline selects the decision threshold after fixing the model parameters. We also tested [joint tuning](https://github.com/beatrizmarques2005/customer-repurchase/tree/experiments/threshold-tuning), but it did not consistently improve holdout F1. [Section 4.1 of the classification notebook](notebooks/03_classification_pipeline.ipynb#4_1) compares the two approaches.

## 📁 Repository Structure

```
customer-repurchase/
├── data/                  # train.csv, test.csv, clientes.csv, sample_submission.csv
├── app/                   # Streamlit app (app.py, theme, i18n, report PDF, views/ for the seven pages)
├── examples/purchase.json # client input example
├── notebooks/             # 01-07
├── outputs/               # submission.csv (Kaggle) and regression_predictions.csv
├── results/               # CV tables, model comparisons, SHAP outputs, run reports (reports/)
├── src/
│   ├── data.py            # loading, customer join, client history
│   ├── cleaning.py        # validity rules
│   ├── features.py        # feature columns
│   ├── history.py         # customer history features (optional)
│   ├── preprocessing.py   # feature engineering, outlier clipping, ColumnTransformer
│   ├── imputation.py      # missing-value handler
│   ├── missing_values.py  # missing-mechanism diagnostics
│   ├── models.py          # models, feature selection, pipeline
│   ├── evaluate.py        # temporal CV, holdout, threshold
│   ├── cache.py           # persistent cache of the steps before the model
│   ├── tuning.py          # Optuna
│   ├── compare.py
│   ├── train.py
│   ├── results.py         # run names, run reports and the comparison of all runs
│   ├── predict.py
│   ├── client.py
│   └── explain.py
├── config.yaml
├── main.py
└── requirements.txt
```

`models/` holds the final models; `outputs/` holds the final predictions. Saved runs sit next to them, with the run name in the file name.

## 👥 Team

Group 10

| Name | Student number |
|---|---|
| Beatriz Marques | 20231605 |
| Joana Geraldes | 20231700 |
| Laura Bernhard | 20231606 |
| Diogo Gaspar | 20260662 |
