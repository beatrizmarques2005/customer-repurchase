"""Compare six decay settings under the temporal validation design of R15."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
R15 = HERE.parent / "r15"
sys.path.insert(0, str(R15))
from settings import ROOT, TASK, REPORTS, np, pd, json, purchases, clean_training_rows
from settings import task_data, make_pipeline, clone, splitter
from src.history import CustomerRepeatRate
from src.features import make_features

PERIODS = ["P3", "P4", "P5", "Holdout"]
# version -> half-life in days, smoothing strength in equivalent purchases
CASES = {"V98": (365, 5), "V104": (90, 5), "V105": (180, 5),
         "V106": (730, 5), "V107": (365, 2), "V108": (365, 10)}
OPTIONS = dict(prior=0.5, smoothing=5, last_n=None, horizon_days=90)


def rates(keys: pd.DataFrame, y: pd.Series, i: np.ndarray, j: np.ndarray) -> dict[str, np.ndarray]:
    """Reuse completed training windows across half-lives, keeping a neutral prior."""
    lookup = CustomerRepeatRate("customer_id", "purchase_date", OPTIONS).fit(keys.iloc[i], y.iloc[i])
    query = keys.iloc[np.r_[i, j]].reset_index(drop=True)
    cutoff = query.purchase_date.to_numpy(dtype="datetime64[D]") - np.timedelta64(90, "D")
    result = {v: np.full(len(query), OPTIONS["prior"]) for v in CASES}
    for key, idx in query.groupby("customer_id").indices.items():
        if key not in lookup.history_:
            continue
        past, totals = lookup.history_[key]
        labels = np.diff(totals)
        age = (cutoff[idx, None] - past).astype(int)
        for half in {h for h, _ in CASES.values()}:
            w = (age > 0) * np.exp2(-age / half)
            success, mass = w @ labels, w.sum(axis=1)
            for version, (days, k) in CASES.items():
                if half == days:
                    result[version][idx] = (success + k * OPTIONS["prior"]) / (mass + k)
    return result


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
        for version, rate in rates(keys, y, i, j).items():
            xx = np.insert(tr, pos, rate[:len(i)], axis=1)
            xv = np.insert(va, pos, rate[len(i):], axis=1)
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
