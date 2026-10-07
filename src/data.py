"""Input loading and customer lookup."""
from pathlib import Path

import pandas as pd
import yaml


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_customers(config):
    columns = config["columns"]
    selected = [columns["customer"], *columns["customer_attributes"]]
    customers = pd.read_csv(config["paths"]["clientes"], usecols=selected)
    if customers[columns["customer"]].duplicated().any():
        raise ValueError("Customer table contains duplicate customer IDs")
    return customers


def join_customers(purchases, customers, config):
    key = config["columns"]["customer"]
    return purchases.merge(customers, on=key, how="left", validate="many_to_one", sort=False)


def make_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
