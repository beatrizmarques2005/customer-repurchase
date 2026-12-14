"""Study customer purchase intervals using only fitted rows and the current purchase."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r16"))
from train import PERIODS, R15, ROOT, TASK, REPORTS, rates, np, pd, json
from train import make_features, make_pipeline, clone, splitter, task_data, purchases, clean_training_rows

CASES = {
    "V98": (),
    "V109": ("median_days", "current_to_median"),
    "V110": ("share_30", "share_60", "share_90"),
    "V111": ("relative_mad",),
    "V112": ("recent_to_older",),
}
CASES["V113"] = sum(CASES.values(), ())


def cycles(keys: pd.DataFrame, x: pd.DataFrame, i: np.ndarray, j: np.ndarray) -> pd.DataFrame:
    """Summarise observed intervals, using a count check before repairing missing gaps.

    Profile statistics exclude the current gap. The trend compares the latest three
    observable gaps, including the current gap when valid, with at least three older gaps.
    """
    ids = np.r_[i, j]
    dates = keys.purchase_date.to_numpy(dtype="datetime64[D]")[ids]
    counts = x.prior_purchase_count.to_numpy()[ids]
    gaps = x.days_since_previous_purchase.to_numpy()[ids]
    values = np.full((len(ids), len(CASES["V113"])), np.nan)
    for positions in keys.iloc[ids].groupby("customer_id").indices.values():
        past = []
        last = None
        for row in positions:
            current = gaps[row]
            if last is not None:
                assert dates[last] < dates[row]
                if not current > 0 and counts[row] == counts[last] + 1:
                    current = float((dates[row] - dates[last]).astype(int))
            if past:
                a = np.asarray(past)
                median = np.median(a)
                values[row, 0] = median
                if current > 0:
                    values[row, 1] = current / median
                values[row, 2:5] = (a[:, None] <= [30, 60, 90]).mean(axis=0)
                if len(a) >= 3:
                    values[row, 5] = np.median(np.abs(a - median)) / median
                observed = past + ([current] if current > 0 else [])
                if len(observed) >= 6:
                    values[row, 6] = np.median(observed[-3:]) / np.median(observed[:-3])
            # Only training rows update state. All validation rows see the same training cutoff.
            if row < len(i):
                if current > 0:
                    past.append(current)
                last = row
    return pd.DataFrame(values, columns=CASES["V113"])



def train(period: str) -> str:
    """Share only preprocessing inside a split and refit the HGB for every variant."""
    path = ROOT / f"results/reports/classifier_f1-{REPORTS['V45']}.json"
    report = json.loads(path.read_text(encoding="utf8"))
    cfg = report["config"]
    frame = clean_training_rows(purchases(cfg, ROOT, "train"), cfg)
    x, y, dates, dev, hold = task_data(frame, cfg, TASK)
    keys = frame.loc[y.index, ["customer_id", "purchase_date"]].copy()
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
        features = cycles(keys, x, i, j)
        if fold == len(folds):
            diagnostic = features.iloc[len(i):].reset_index(drop=True)
            diagnostic.insert(0, "ID", rows.ID.to_numpy())
            diagnostic.to_csv(HERE / f"{period}_features.csv", index=False)
        for version, names in CASES.items():
            # HGB learns how to route missing cycle statistics within the training fold.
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
