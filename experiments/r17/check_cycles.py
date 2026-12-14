"""Audit cycle features, missing history and shared errors across the four windows."""
from cycles import pd, np, ROOT, REPORTS, HERE, R15, PERIODS, CASES, TASK
from cycles import json, purchases, clean_training_rows, task_data, cycles


def verify_history() -> None:
    """Check time ordering, skipped purchases and validation independence."""
    cfg = json.loads((ROOT / f"results/reports/classifier_f1-{REPORTS['V45']}.json").read_text())["config"]
    f = clean_training_rows(purchases(cfg, ROOT, "train"), cfg)
    x, y, d, dev, h = task_data(f, cfg, TASK)
    keys = f.loc[y.index, ["customer_id", "purchase_date"]].copy()
    keys.purchase_date = pd.to_datetime(d)
    i, j = np.flatnonzero(dev), np.flatnonzero(h)
    z = cycles(keys, x, i, j)
    observed = z.iloc[len(i):].reset_index(drop=True)
    keep = np.arange(0, len(j), 19)[::-1]
    subset = cycles(keys, x, i, j[keep]).iloc[len(i):]
    np.testing.assert_allclose(subset.values, observed.iloc[keep].values, equal_nan=True)
    prefix = cycles(keys, x, i[:len(i)//2], np.array([], dtype=int))
    np.testing.assert_allclose(z.iloc[:len(prefix)].values, prefix.values, equal_nan=True)
    dates = pd.to_datetime(["2020-01-01","2020-01-11","2020-01-31","2020-02-29",
                            "2020-04-29","2020-06-08","2020-07-28","2020-10-26"])
    k = pd.DataFrame({"customer_id": 1, "purchase_date": dates})
    a = pd.DataFrame({"prior_purchase_count": [0,1,2,4,5,6,7,8],
                      "days_since_previous_purchase": [np.nan,10,np.nan,np.nan,60,40,50,90]})
    last = cycles(k, a, np.arange(7), np.array([7])).iloc[-1]
    np.testing.assert_allclose(last, [40,90/40,2/5,1,1,20/40,50/20])
    stored = pd.read_csv(HERE / "Holdout_features.csv")
    assert np.array_equal(stored.ID, f.loc[y.index[h], "ID"])
    np.testing.assert_allclose(stored.drop(columns="ID"), observed, equal_nan=True)


def audit() -> None:
    """Quantify corrections to the five models' common errors at the chosen thresholds."""
    scores = pd.read_csv(HERE / "resultados.csv").set_index(["period", "version"])
    old = pd.read_csv(R15 / "inputs/decisoes.csv")
    records, coverage, changes = [], [], []
    for period in PERIODS + ["Test"]:
        f = pd.read_csv(HERE / f"{period}_features.csv").set_index("ID")
        coverage.append(dict(period=period, rows=len(f), **f.notna().sum().to_dict()))
        frame = pd.read_csv(HERE / f"{period}.csv", float_precision="round_trip")
        block = frame if period == "Test" else frame[frame.fold == 6]
        for version in CASES:
            delta = (block[version] - block.V98).abs()
            changes.append(dict(period=period, version=version, rows=len(block),
                                changed=(delta > 1e-12).sum(), mean_absolute_change=delta.mean()))
        if period == "Test":
            assert np.array_equal(frame.ID, f.index)
            continue
        test = frame[frame.fold == 6]
        ref = old[old.period == period]
        assert np.array_equal(test.ID, ref.ID) and np.array_equal(test.ID, f.index)
        y = test.truth.to_numpy(dtype=int)
        votes = ref[["V45","V69","V83","V87","H12"]]
        fn = (y == 1) & ~votes.any(axis=1).to_numpy()
        fp = (y == 0) & votes.all(axis=1).to_numpy()
        for version in CASES:
            row = scores.loc[(period,version)]
            pred = test[version].to_numpy() >= row.threshold
            assert np.isclose(2*(y*pred).sum()/(y.sum()+pred.sum()), row.f1)
            assert row.fp == sum(pred & (y == 0)) and row.fn == sum(~pred & (y == 1))
            records.append(dict(period=period, version=version, common_fp=fp.sum(), common_fn=fn.sum(),
                                corrected_fp=sum(fp & ~pred), corrected_fn=sum(fn & pred)))
    pd.DataFrame(changes).to_csv(HERE / "probabilidades_vs_v98.csv", index=False)
    pd.DataFrame(records).to_csv(HERE / "erros_comuns.csv", index=False)
    pd.DataFrame(coverage).to_csv(HERE / "cobertura.csv", index=False)


if __name__ == "__main__":
    verify_history()
    audit()
