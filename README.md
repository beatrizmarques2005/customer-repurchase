# Customer Repurchase Prediction

Exploratory Topics of AI · Data Science Degree · NOVA IMS

Given a customer's purchase, we predict whether they buy again within 90 days ([Kaggle competition](https://www.kaggle.com/competitions/customer-repurchase-prediction)) and how much they are expected to spend in that period.

## ⚙️ Setup

Requires Python 3.11 or later (tested with 3.13).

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
| `python main.py compare --task all` | Cross-validates every candidate model, tunes the best `tuning.top_k` and writes `results/<task>_model_comparison.csv` (slow; used to choose `<task>.model`) |
| `python main.py train --task all` | Trains the classifier and the regressor (returning customers only) and saves them in `models/` |
| `python main.py train --task all --tune` | Same, with Optuna tuning before the final fit |
| `python main.py predict` | Writes `outputs/submission.csv` (Kaggle) and `outputs/regression_predictions.csv` (predicted returners) |
| `python main.py client --input examples/purchase.json` | Scores one purchase: repeat probability, decision and expected 90-day spend |
| `python main.py client customer_id=258332 purchase_date=2025-03-01 "Total Bruto=300" "Total Liquido=280" "Total a Pagar=344"` | Returning customer: the purchase history is rebuilt from `train.csv` |
| `python main.py client customer_id=999999 purchase_date=2025-03-01 "Total Bruto=300"` | New customer (first purchase) |
| `python main.py explain` | SHAP plots and importances of both models in `results/explain/` |
| `streamlit run app/app.py` | Opens the web app (needs the trained models): prediction, dashboard and about |

`--task` also accepts `classification` or `regression`. Training writes the CV and holdout scores to `results/<task>_cv.csv` and a summary to `results/run_report.json`.

The spend is predicted only for purchases the classifier says will return (0 otherwise). With `regression.combine: expected_value` it is the probability of returning times the spend predicted for a returning customer.

## 🖥️ App

`streamlit run app/app.py` (from the repository root, after `train`) opens the commercial-team interface of *Everything & Then Some* in the browser. The pages are in the sidebar, which also switches between English and Portuguese and between light and dark mode:

| Page | Content |
|---|---|
| **Predict** | Enter a purchase (or load a random one from `test.csv`) for a new or returning customer: return probability against the threshold, expected 90-day spend, a recommended action and the SHAP drivers of that prediction |
| **Dashboard** | *Sales history*: revenue, 90-day repeat rate and customer value with filters (period, region, island, salesperson, payment); *Open purchases*: `test.csv` scored by the models, turned into a downloadable action list |
| **About** | The business problem, the data, the modelling approach, the holdout scores (read from `results/run_report.json`) and the SHAP importances |

Every prediction goes through `src/` (the same code as `main.py client` and `main.py predict`), so the app and the terminal always agree.

## 📓 Notebooks

| Notebook | Content |
|---|---|
| `01_data_exploration_and_cleaning` | Data exploration, quality issues and cleaning decisions |
| `02_features_and_preprocessing` | Feature engineering, preprocessing steps, outliers, encoders and the temporal folds |
| `03_classification_pipeline` | Classification training step by step: CV, threshold, holdout |
| `04_regression_pipeline` | Regression training step by step, target transformation, coherence with the classifier |
| `05_prediction_and_client` | Test predictions, client and a check against the terminal pipeline |
| `06_explainability` | SHAP for both models, `month` ablation and business discussion |

Notebooks 03 and 04 save the models used by 05 and 06.

## 📁 Repository Structure

```
customer-repurchase/
├── data/                  # train.csv, test.csv, clientes.csv, sample_submission.csv
├── app/                   # Streamlit app (app.py, theme, i18n, views/ for the three pages)
├── examples/purchase.json # client input example
├── notebooks/             # 01-06
├── outputs/               # submission.csv (Kaggle) and regression_predictions.csv
├── results/               # CV tables, model comparisons, SHAP outputs
├── src/
│   ├── data.py            # loading, customer join, client history
│   ├── cleaning.py        # validity rules
│   ├── features.py        # feature columns
│   ├── preprocessing.py   # feature engineering, outlier clipping, ColumnTransformer
│   ├── imputation.py      # missing-value handler
│   ├── missing_values.py  # missing-mechanism diagnostics
│   ├── models.py          # models, feature selection, pipeline
│   ├── evaluate.py        # temporal CV, holdout, threshold
│   ├── tuning.py          # Optuna
│   ├── compare.py
│   ├── train.py
│   ├── predict.py
│   ├── client.py
│   └── explain.py
├── config.yaml
├── main.py
└── requirements.txt
```

`models/` is created by `train` (not in git); `outputs/` holds the final predictions.

## 👥 Team

Group 10

| Name | Student number |
|---|---|
| Beatriz Marques | 20231605 |
| Joana Geraldes | 20231700 |
| Laura Bernhard | 20231606 |
| Diogo Gaspar | 20260662 |
