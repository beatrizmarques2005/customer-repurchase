"""Read purchases and attach configured customer metadata."""
import pandas as pd


def path(config, root, name):
    value = config["paths"][name]
    if name in {"train", "test", "clientes", "sample_submission"}:
        return root / config["paths"]["data_dir"] / value
    return root / value


def customers(config, root):
    key = config["columns"]["customer_id"]
    keep = config["clientes"]["keep"]
    table = pd.read_csv(path(config, root, "clientes"))
    return table[[key, *keep]].drop_duplicates(subset=key, keep="first")


def attach_customers(frame, config, root):
    key = config["columns"]["customer_id"]
    frame = frame.copy()
    if key not in frame:
        frame[key] = pd.NA
    frame[key] = pd.to_numeric(frame[key], errors="coerce").astype("Int64")
    return frame.merge(customers(config, root), on=key, how="left", sort=False, validate="many_to_one")


def purchases(config, root, split):
    return attach_customers(pd.read_csv(path(config, root, split)), config, root)
