"""Verify combined features and compare predictions to previous experiments."""
from combined import pd, np, HERE, R15, PERIODS, CASES


def verify_history() -> None:
    """Check all SHAP rows and revalidate the three controls when old run files are available."""
    importance = pd.read_csv(HERE / "shap.csv")
    for version, columns in CASES.items():
        subset = importance[importance.version == version]
        assert len(subset) == len(columns) and set(subset.feature) == set(columns)
    for period in PERIODS + ["Test"]:
        predictions = pd.read_csv(HERE / f"{period}.csv", float_precision="round_trip")
        features = pd.read_csv(HERE / f"{period}_features.csv")
        assert list(features.columns[1:]) == list(CASES["V120"])
        for src, version in [("r17", "V113"), ("r18", "V119")]:
            folder = HERE.parent / src
            if (folder / f"{period}.csv").exists():
                control = pd.read_csv(folder / f"{period}.csv", float_precision="round_trip")
                assert np.array_equal(control.ID, predictions.ID)
                for col in ["V98", version]:
                    np.testing.assert_allclose(control[col], predictions[col], rtol=0, atol=1e-12)
            if (folder / f"{period}_features.csv").exists():
                past = pd.read_csv(folder / f"{period}_features.csv")
                pd.testing.assert_frame_equal(features[past.columns], past)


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
