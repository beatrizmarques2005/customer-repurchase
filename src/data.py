"""Read purchases and attach configured customer metadata.

Train, predict and client all load data through here, so the customer join is identical at
training and at inference time.
"""
from pathlib import Path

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
