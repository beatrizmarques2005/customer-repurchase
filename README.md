# Customer Repurchase Prediction

Exploratory Topics of AI · Data Science Degree · NOVA IMS

Given a customer's purchase, we predict whether they buy again within 90 days ([Kaggle competition](https://www.kaggle.com/competitions/customer-repurchase-prediction)) and how much they are expected to spend in that period.

## ⚙️ Setup

Requires Python 3.10+.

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

All choices (paths, cleaning rules, features, preprocessing, CV, models, search spaces, threshold) live in `config.yaml`.

| Command | What it does |
|---|---|
| `python main.py train --task classification` | Fits the repurchase classifier, saves `models/classifier.joblib` |
| `python main.py train --task regression` | Fits the spend regressor on returning customers only, saves `models/regressor.joblib` |
| `python main.py train --task all` | Both of the above |
| `python main.py train --task all --tune` | Runs Optuna on the configured search space before the final fit |
| `python main.py predict` | Loads the saved models and writes `outputs/submission.csv` and `outputs/regression_predictions.csv` |
| `python main.py client --input purchase.json` | Scores one purchase and prints the repeat probability, decision and expected 90-day spend |
| `python main.py client customer_id=123 "Total a Pagar=250" ...` | Same, with `key=value` fields |

Training writes the cross-validation table (train, validation and gap per metric) to `results/<task>_cv.csv` and a summary to `results/run_report.json`.

Spend is 0 whenever the classifier predicts no repurchase. `train.csv` has no `spend_next_90d` column, so until it is provided the regressor trains on a proxy built from later purchases in the training data (`regression.observed_future_90d_proxy_if_missing` in `config.yaml`).

## 📁 Repository Structure

```
customer-repurchase/
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── clientes.csv
│   └── sample_submission.csv
├── notebooks/
├── src/
│   ├── data.py            # loading and customer join
│   ├── cleaning.py        # row-preserving cleaning rules
│   ├── features.py        # feature building
│   ├── preprocessing.py   # ColumnTransformer
│   ├── models.py          # model registries and pipelines
│   ├── evaluate.py        # cross-validation
│   ├── tuning.py          # Optuna search
│   ├── train.py
│   ├── predict.py
│   └── client.py
├── config.yaml
├── main.py
├── requirements.txt
└── Guidelines.pdf
```

## 👥 Team

Group 10

| Name | Student number |
|---|---|
| Beatriz Marques | 20231605 |
| Joana Geraldes | 20231700 |
| Laura Bernhard | 20231606 |
| Diogo Gaspar | 20260662 |
