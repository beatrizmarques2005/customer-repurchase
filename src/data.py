"""Data loading, customer join and the purchase history used by the client."""
from pathlib import Path

import numpy as np
import pandas as pd


def path(config: dict, root: Path, name: str) -> Path:
    """Resolve a ``paths`` entry; the data files live inside ``paths.data_dir``, the rest under the root."""
    value = config["paths"][name]
    if name in {"train", "test", "clientes", "sample_submission"}:
        return root / config["paths"]["data_dir"] / value
    return root / value


def customers(config: dict, root: Path) -> pd.DataFrame:
    """Load the customer table with the ID and the ``clientes.keep`` columns, one row per ID."""
    key = config["columns"]["customer_id"]
    keep = config["clientes"]["keep"]
    table = pd.read_csv(path(config, root, "clientes"))
    return table[[key, *keep]].drop_duplicates(subset=key, keep="first")


def attach_customers(frame: pd.DataFrame, config: dict, root: Path) -> pd.DataFrame:
    """Left-join the customer attributes onto a purchase frame, keeping every row and its order.

    The ID is coerced to a nullable integer so that string IDs (as typed in ``client``) match
    ``clientes.csv``; a missing or unparsable ID just leaves the customer attributes empty.
    """
    key = config["columns"]["customer_id"]
    frame = frame.copy()
    if key not in frame:
        frame[key] = pd.NA
    frame[key] = pd.to_numeric(frame[key], errors="coerce").astype("Int64")
    return frame.merge(customers(config, root), on=key, how="left", sort=False, validate="many_to_one")


def purchases(config: dict, root: Path, split: str) -> pd.DataFrame:
    """Read the ``train`` or ``test`` file and attach the customer attributes (no cleaning)."""
    return attach_customers(pd.read_csv(path(config, root, split)), config, root)


def customer_history(purchase: dict, config: dict, root: Path) -> dict:
    """Rebuild the historical fields of a new purchase from the customer's earlier purchases in train.csv.

    A customer with no earlier purchase in train gets prior_purchase_count = 0 (first purchase), so the
    first-purchase rules of the missing-value handler apply. Gaps are between earlier purchases only,
    matching how the dataset defines prior_mean_gap_days.
    """
    cols = config["columns"]
    customer = pd.to_numeric(pd.Series([purchase.get(cols["customer_id"])]), errors="coerce").iloc[0]
    date = pd.to_datetime(purchase.get(cols["date"]), errors="coerce")
    if pd.isna(customer) or pd.isna(date):
        return {}
    train = pd.read_csv(path(config, root, "train"))
    train[cols["date"]] = pd.to_datetime(train[cols["date"]], errors="coerce")
    past = train[(train[cols["customer_id"]] == customer) & (train[cols["date"]] < date)]
    past = past.sort_values(cols["date"])
    if past.empty:
        return {"prior_purchase_count": 0}

    amount = pd.to_numeric(past[config["client"]["history_amount_column"]], errors="coerce").fillna(0)
    dates = past[cols["date"]]
    last = past.iloc[-1]
    days_since = (date - dates.iloc[-1]).days
    gaps = dates.diff().dt.days.dropna()
    count = len(past)
    if pd.notna(last["prior_purchase_count"]):
        count = max(count, int(last["prior_purchase_count"]) + 1)
    total = (last["prior_total_spend"] if pd.notna(last["prior_total_spend"]) else 0) + amount.iloc[-1]

    history = {
        "days_since_previous_purchase": days_since,
        "customer_tenure_days": last["customer_tenure_days"] + days_since,
        "prior_purchase_count": count,
        "prior_total_spend": total,
        "prior_mean_purchase_value": total / count,
        "prior_std_purchase_value": amount.std(),
        "prior_min_purchase_value": np.nanmin([last["prior_min_purchase_value"], amount.iloc[-1]]),
        "prior_max_purchase_value": np.nanmax([last["prior_max_purchase_value"], amount.iloc[-1]]),
        "prior_mean_gap_days": gaps.mean(),
        "prior_std_gap_days": gaps.std(),
    }
    for days in (30, 90, 180, 365):
        window = dates >= date - pd.Timedelta(days=days)
        history[f"purchase_count_{days}d"] = int(window.sum())
        history[f"spend_{days}d"] = float(amount[window].sum())
    return history
