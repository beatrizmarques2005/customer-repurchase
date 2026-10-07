# Customer Repurchase Prediction

Exploratory Topics of AI · Data Science Degree · NOVA IMS

Will a customer buy again within 90 days, and if so, how much will they spend? Two models answer these questions on the data from the [Kaggle competition](https://www.kaggle.com/competitions/customer-repurchase-prediction).

## ⚙️ Setup

Run all commands from the repository root.

**macOS / Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Windows (cmd)**

```bat
py -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

## ▶️ Usage

| Command | What it does |
| --- | --- |
| `python main.py train --task all` | Trains both models; use `classification` or `regression` for one. Writes `models/*.joblib` and `results/*_cv.csv`. |
| `python main.py predict` | Uses the saved models on `data/test.csv`. Writes `outputs/submission.csv` and `outputs/regression_predictions.csv`. |
| `python main.py client --input examples/purchase.json` | Scores one purchase and prints the repurchase probability, the decision and the expected spend. |

Fields can also be passed directly, e.g. `python main.py client customer_id=519184 purchase_date=2026-08-22`. Missing fields are imputed.

All choices (features, cleaning rules, encoder, scaler, models, CV, tuning, threshold) live in `config.yaml`.

The spend model learns only from customers who came back; when the classifier predicts no repurchase, spend is 0. `train.csv` has no spend column, so the target is built from each customer's purchases in the following 90 days.

## 📁 Repository Structure

```text
.
├── data/                 # train, test, clientes, sample_submission
├── examples/             # sample purchase for the client
├── notebooks/
├── src/
│   ├── data.py           # loading and customer join
│   ├── cleaning.py       # validity rules
│   ├── features.py       # feature table
│   ├── preprocessing.py  # imputation, encoding, scaling
│   ├── models.py         # model registries
│   ├── evaluate.py       # time-ordered CV
│   ├── tuning.py         # Optuna search
│   ├── train.py
│   ├── predict.py
│   └── client.py
├── config.yaml
├── main.py
├── requirements.txt
└── Guidelines.pdf
```

## 👥 Team

| Name | Student ID |
| --- | --- |
| Beatriz Marques | 20231605 |
| Joana Geraldes | 20231700 |
| Laura Bernhard | 20231606 |
| Diogo Gaspar | 20260662 |
