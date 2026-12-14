"""Compare spending and commercial history features against V98 in the R17 windows."""
from collections import Counter
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r16"))
from train import PERIODS, R15, ROOT, TASK, REPORTS, rates, np, pd, json
from train import make_features, make_pipeline, clone, splitter, task_data, purchases, clean_training_rows

CATEGORIES = ("salesperson", "payment_type", "transport_method")
CASES = {
    "V98": (),
    "V114": ("ticket_to_median", "ticket_rank"),
    "V115": ("recent_ticket_ratio",),
    "V116": ("ticket_relative_mad",),
    "V117": ("mean_discount", "discount_delta", "discounted_share"),
    "V118": tuple(f"{c}_unfamiliarity" for c in CATEGORIES),
}
CASES["V119"] = sum(CASES.values(), ())


def commercial(keys: pd.DataFrame, x: pd.DataFrame, i: np.ndarray, j: np.ndarray) -> pd.DataFrame:
    """Compare each purchase with earlier training rows for that customer.

    The ticket trend uses the row's own historical aggregates. All other
    profiles are updated only after scoring a training row.
    """
    ids = np.r_[i, j]
    rows = x.iloc[ids].reset_index(drop=True)
    dates = keys.purchase_date.to_numpy(dtype="datetime64[D]")[ids]
    amount = keys["Total a Pagar"].to_numpy(dtype=float)[ids]
    discount = rows.discount_rate.to_numpy()
    categories = rows[list(CATEGORIES)].to_numpy()
    assert np.isfinite(amount).all() and (amount > 0).all()
    assert rows.discount_rate.between(0, 1).all()
    data = np.full((len(ids), len(CASES["V119"])), np.nan)
    # The current ticket and prior_total_spend both include taxes.
    older_n = rows.prior_purchase_count - rows.purchase_count_90d
    older_spend = rows.prior_total_spend - rows.spend_90d
    recent_mean = (rows.spend_90d + amount) / (rows.purchase_count_90d + 1)
    valid = (older_n > 0) & (older_spend > 0) & (rows.purchase_count_90d > 0)
    data[:, 2] = (recent_mean * older_n / older_spend.where(valid)).to_numpy()
    for positions in keys.iloc[ids].groupby("customer_id").indices.values():
        amounts = []
        discounts = []
        hist = [Counter() for _ in CATEGORIES]
        last = None
        for row in positions:
            if amounts:
                assert dates[last] < dates[row]
                past = np.asarray(amounts)
                median = np.median(past)
                data[row, 0] = amount[row] / median
                data[row, 1] = ((past < amount[row]).mean() + (past <= amount[row]).mean()) / 2
                if len(past) >= 3:
                    data[row, 3] = np.median(np.abs(past - median)) / median
                typical = np.mean(discounts)
                data[row, 4:7] = typical, discount[row] - typical, np.mean(np.asarray(discounts) > 0)
                for col, value in enumerate(categories[row]):
                    total = sum(hist[col].values())
                    if total and pd.notna(value):
                        data[row, 7+col] = 1 - hist[col][value] / total
            if row < len(i):
                amounts.append(amount[row])
                discounts.append(discount[row])
                for col, value in enumerate(categories[row]):
                    if pd.notna(value):
                        hist[col][value] += 1
                last = row
    assert not np.isinf(data).any()
    return pd.DataFrame(data, columns=CASES["V119"])


def train(period: str) -> str:
    """Share only preprocessing inside a split and refit the HGB for every variant."""
    path = ROOT / f"results/reports/classifier_f1-{REPORTS['V45']}.json"
    report = json.loads(path.read_text(encoding="utf8"))
    cfg = report["config"]
    frame = clean_training_rows(purchases(cfg, ROOT, "train"), cfg)
    x, y, dates, dev, hold = task_data(frame, cfg, TASK)
    keys = frame.loc[y.index, ["customer_id", "purchase_date", "Total a Pagar"]].copy()
    dates = pd.to_datetime(dates)
    pipe = make_pipeline(cfg, TASK)
    pipe[-1].set_params(**report["model_params"])
    if period == "Test":
        test = purchases(cfg, ROOT, "test")
        keys = pd.concat([keys, test[keys.columns]], ignore_index=True)
        dates = pd.to_datetime(keys.purchase_date)
        x = pd.concat([x, make_features(test, cfg)], ignore_index=True)
        folds = [(np.arange(len(y)), np.arange(len(y), len(x)))]
    else:
        outer = splitter(cfg, TASK, dates[dev])[2:] + [(np.flatnonzero(dev), np.flatnonzero(hold))]
        a, b = outer[PERIODS.index(period)]
        folds = [(a[i], a[j]) for i, j in splitter(cfg, TASK, dates.iloc[a])] + [(a, b)]
    keys["purchase_date"] = dates
    predictions = []
    for fold, (i, j) in enumerate(folds, 1):
        gap = (dates.iloc[j].min() - dates.iloc[i].max()).days
        assert gap > 90 and i.max() < len(y)
        if period == "Test":
            rows = test[["ID"]].copy()
        else:
            rows = frame.loc[y.index[j], ["ID", "customer_id"]].copy()
            rows = rows.assign(truth=y.iloc[j].to_numpy(), fold=fold, gap=gap)
        prep = clone(pipe[:-1])
        target = y.iloc[i].to_numpy()
        tr = prep.fit_transform(x.iloc[i], target)
        va = prep.transform(x.iloc[j])
        cols = prep.named_steps["prep"].get_feature_names_out()
        pos = next(n for n, col in enumerate(cols) if col.startswith("categorical__"))
        rate = rates(keys, y, i, j)["V98"]
        base = np.insert(tr, pos, rate[:len(i)], axis=1)
        valid = np.insert(va, pos, rate[len(i):], axis=1)
        features = commercial(keys, x, i, j)
        if fold == len(folds):
            diagnostic = features.iloc[len(i):].reset_index(drop=True)
            diagnostic.insert(0, "ID", rows.ID.to_numpy())
            diagnostic.to_csv(HERE / f"{period}_features.csv", index=False)
        for version, names in CASES.items():
            # HGB learns how to route missing commercial statistics within the training fold.
            extra = features[list(names)].to_numpy()
            xx = np.column_stack((base, extra[:len(i)]))
            xv = np.column_stack((valid, extra[len(i):]))
            rows[version] = clone(pipe[-1]).fit(xx, target).predict_proba(xv)[:, 1]
        predictions.append(rows)
        print(period, fold, len(i), len(j), flush=True)
    data = pd.concat(predictions, ignore_index=True)
    assert data.ID.is_unique and data.notna().all().all()
    data.to_csv(HERE / f"{period}.csv", index=False)
    return period


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(train, PERIODS + ["Test"])))
