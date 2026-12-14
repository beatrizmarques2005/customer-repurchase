"""Combine purchase cycles and commercial history under the existing R16 validation plan."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r16"))
from train import PERIODS, R15, ROOT, TASK, REPORTS, rates, np, pd, json
from train import make_features, make_pipeline, clone, splitter, task_data, purchases, clean_training_rows


sys.path.insert(0, str(HERE.parent / "r17"))
sys.path.insert(0, str(HERE.parent / "r18"))
from sklearn.ensemble import HistGradientBoostingClassifier
from cycles import cycles, CASES as CYCLE
from commercial import commercial, CASES as COMMERCIAL

CASES = {
    "V98": (),
    "V113": CYCLE["V113"],
    "V119": COMMERCIAL["V119"],
    "V120": COMMERCIAL["V119"] + CYCLE["V113"],
    "V121": COMMERCIAL["V119"] + CYCLE["V111"],
    "V122": CYCLE["V113"] + COMMERCIAL["V116"],
    "V123": COMMERCIAL["V119"] + CYCLE["V109"],
    "V124": COMMERCIAL["V119"] + CYCLE["V112"],
}
NEW = list(CASES)[3:]


def explain(model: HistGradientBoostingClassifier, matrix: np.ndarray, names: tuple[str, ...], version: str) -> pd.DataFrame:
    """Rank the extra features by mean absolute TreeSHAP on unseen holdout purchases."""
    from src.explain import shap
    values = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")(matrix)
    np.testing.assert_allclose(values.base_values + values.values.sum(axis=1),
                               model.decision_function(matrix), atol=1e-7)
    importance = np.abs(values.values).mean(axis=0)
    extra = importance[-len(names):]
    return pd.DataFrame({"version": version, "feature": names, "mean_abs_shap": extra,
                         "rank_all": [1 + (importance > v).sum() for v in extra],
                         "share": extra / importance.sum()}).sort_values("rank_all")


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
    explanations = []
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
        features = pd.concat([commercial(keys, x, i, j), cycles(keys, x, i, j)], axis=1)
        assert features.columns.is_unique
        if fold == len(folds):
            diagnostic = features.iloc[len(i):].reset_index(drop=True)
            diagnostic.insert(0, "ID", rows.ID.to_numpy())
            diagnostic.to_csv(HERE / f"{period}_features.csv", index=False)
        for version, names in CASES.items():
            # HGB learns how to route missing commercial statistics within the training fold.
            extra = features[list(names)].to_numpy()
            xx = np.column_stack((base, extra[:len(i)]))
            xv = np.column_stack((valid, extra[len(i):]))
            model = clone(pipe[-1]).fit(xx, target)
            rows[version] = model.predict_proba(xv)[:, 1]
            if period == "Holdout" and fold == len(folds) and names:
                explanations.append(explain(model, xv, names, version))
        predictions.append(rows)
        print(period, fold, len(i), len(j), flush=True)
    data = pd.concat(predictions, ignore_index=True)
    assert data.ID.is_unique and data.notna().all().all()
    if explanations:
        pd.concat(explanations).to_csv(HERE / "shap.csv", index=False)
    data.to_csv(HERE / f"{period}.csv", index=False)
    return period


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(train, PERIODS + ["Test"])))
