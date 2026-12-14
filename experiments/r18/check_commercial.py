"""Audit spending features, missing history and shared errors across the four windows."""
from commercial import pd, np, ROOT, REPORTS, HERE, R15, PERIODS, CASES, TASK
from commercial import json, purchases, clean_training_rows, task_data, commercial


def verify_history() -> None:
    """Check time ordering, monetary units and validation independence."""
    cfg = json.loads((ROOT / f"results/reports/classifier_f1-{REPORTS['V45']}.json").read_text())["config"]
    f = clean_training_rows(purchases(cfg, ROOT, "train"), cfg)
    x, y, d, dev, h = task_data(f, cfg, TASK)
    keys = f.loc[y.index, ["customer_id", "purchase_date", "Total a Pagar"]].copy()
    keys.purchase_date = pd.to_datetime(d)
    i, j = np.flatnonzero(dev), np.flatnonzero(h)
    z = commercial(keys, x, i, j)
    observed = z.iloc[len(i):].reset_index(drop=True)
    keep = np.arange(0, len(j), 19)[::-1]
    subset = commercial(keys, x, i, j[keep]).iloc[len(i):]
    np.testing.assert_allclose(subset.values, observed.iloc[keep].values, equal_nan=True)
    prefix = commercial(keys, x, i[:len(i)//2], np.array([], dtype=int))
    np.testing.assert_allclose(z.iloc[:len(prefix)].values, prefix.values, equal_nan=True)
    k = pd.DataFrame({"customer_id": 1, "purchase_date": pd.date_range("2020-01-01", periods=4),
                      "Total a Pagar": [10.,20.,30.,20.]})
    a = pd.DataFrame({"prior_purchase_count": [0,1,2,3], "prior_total_spend": [0.,10.,30.,60.],
                      "purchase_count_90d": [0,1,1,1], "spend_90d": [0.,10.,20.,30.],
                      "discount_rate": [0.,0.1,0.2,0.3], "salesperson": ["a","a","b","a"],
                      "payment_type": [None,"p",None,"p"], "transport_method": ["x","y","x","z"]})
    last = commercial(k, a, np.arange(3), np.array([3])).iloc[-1]
    np.testing.assert_allclose(last, [1, .5, 25/15, .5, .1, .2, 2/3, 1/3, 0, 1])
    related = {"ticket_to_median": "recent_vs_historical_ticket",
               "recent_ticket_ratio": "spend_ratio_90_to_365",
               "ticket_relative_mad": "prior_std_purchase_value",
               "mean_discount": "discount_rate", "discount_delta": "discount_rate"}
    pairs = []
    for new, old in related.items():
        old_values = x.iloc[j][old].reset_index(drop=True)
        pairs.append(dict(feature=new, existing=old, n=(observed[new].notna() & old_values.notna()).sum(),
                          spearman=observed[new].corr(old_values, method="spearman")))
    pd.DataFrame(pairs).to_csv(HERE / "correlacoes.csv", index=False)
    stored = pd.read_csv(HERE / "Holdout_features.csv")
    assert np.array_equal(stored.ID, f.loc[y.index[h], "ID"])
    np.testing.assert_allclose(stored.drop(columns="ID"), observed, equal_nan=True)


def audit() -> None:
    """Quantify corrections to the five models' common errors at the chosen thresholds."""
    scores = pd.read_csv(HERE / "resultados.csv").set_index(["period", "version"])
    old = pd.read_csv(R15 / "inputs/decisoes.csv")
    records, coverage, changes, matched = [], [], [], []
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
            for threshold in sorted({row.threshold, scores.loc[(period, "V98"), "threshold"]}):
                baseline = test.V98.to_numpy() >= threshold
                variant = test[version].to_numpy() >= threshold
                matched.append(dict(period=period, version=version, threshold=threshold,
                                    f1=2*(variant*y).sum()/(variant.sum()+y.sum()),
                                    baseline_f1=2*(baseline*y).sum()/(baseline.sum()+y.sum()),
                                    shared_fn_fixed=sum(fn & variant),
                                    baseline_shared_fn_fixed=sum(fn & baseline),
                                    gained=sum(fn & variant & ~baseline),
                                    lost=sum(fn & ~variant & baseline)))
            records.append(dict(period=period, version=version, common_fp=fp.sum(), common_fn=fn.sum(),
                                corrected_fp=sum(fp & ~pred), corrected_fn=sum(fn & pred)))
    pd.DataFrame(matched).to_csv(HERE / "limiar_comum.csv", index=False)
    pd.DataFrame(changes).to_csv(HERE / "probabilidades_vs_v98.csv", index=False)
    pd.DataFrame(records).to_csv(HERE / "erros_comuns.csv", index=False)
    pd.DataFrame(coverage).to_csv(HERE / "cobertura.csv", index=False)


if __name__ == "__main__":
    verify_history()
    audit()
