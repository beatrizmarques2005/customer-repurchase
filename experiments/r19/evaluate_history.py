"""Evaluate the combined variants and prepare local Kaggle files without submitting."""
import hashlib
from combined import NEW, CASES, PERIODS, HERE, R15, ROOT, np, pd
from compare import choose, differences
from sklearn.metrics import f1_score


def evaluate() -> pd.DataFrame:
    """Compare thresholds on the same purchases and bootstrap customers in pairs."""
    previous = pd.read_csv(R15 / "resultados.csv").query("model == 'Recente'").set_index("period")
    results = []
    draws = None
    boot = {}
    for period in PERIODS:
        frame = pd.read_csv(HERE / f"{period}.csv", float_precision="round_trip")
        inner, test = frame[frame.fold < 6], frame[frame.fold == 6]
        assert set(inner.fold) == set(range(1, 6)) and frame.gap.min() > 90
        truth = test.truth.to_numpy(dtype=int)
        _, base_t = choose(inner, "V98")
        base = test.V98.to_numpy() >= base_t
        assert base_t == previous.loc[period, "threshold"]
        assert abs(f1_score(truth, base) - previous.loc[period, "f1"]) < 1e-12
        if period == "Holdout":
            customers, idx = np.unique(test.customer_id, return_inverse=True)
            n = len(customers)
            assert len(test) == 970 and n == 228
            draws = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=5000)
        for version, names in CASES.items():
            score, t = choose(inner, version)
            p = test[version].to_numpy()
            decision = p >= t
            assert np.isclose(score, f1_score(inner.truth, inner[version] >= t))
            results.append(dict(version=version, features="|".join(names) or "V98", period=period,
                                threshold=t, inner_f1=score, f1=f1_score(truth, decision),
                                f1_at_v98_threshold=f1_score(truth, p >= base_t),
                                fp=int((decision & (truth == 0)).sum()),
                                fn=int((~decision & (truth == 1)).sum()),
                                **differences(truth, base, decision)))
            if period == "Holdout":
                totals = draws @ np.column_stack([np.bincount(idx, weights=v)
                                                  for v in (truth * decision, truth + decision)])
                boot[version] = 2 * totals[:, 0] / totals[:, 1]
    scores = pd.DataFrame(results)
    scores.to_csv(HERE / "resultados.csv", index=False)
    summary = scores.pivot(index="version", columns="period", values="f1").loc[list(CASES), PERIODS]
    summary["media"] = summary[PERIODS[:3]].mean(axis=1)
    summary["pior"] = summary[PERIODS[:3]].min(axis=1)
    summary["delta_v98"] = summary.Holdout - summary.loc["V98", "Holdout"]
    for key in CASES:
        summary.loc[key, ["low", "high"]] = np.quantile(boot[key] - boot["V98"], [.025, .975])
    summary["delta_v119"] = summary.Holdout - summary.loc["V119", "Holdout"]
    for key in CASES:
        bounds = np.quantile(boot[key] - boot["V119"], [.025, .975])
        summary.loc[key, ["low_v119", "high_v119"]] = bounds
    h = scores[scores.period == "Holdout"].set_index("version")
    summary = h[["features", "threshold"]].join(summary).join(h[["f1_at_v98_threshold","fp","fn"]])
    summary.to_csv(HERE / "resumo.csv")
    print(summary.drop(columns="features").round(5).to_string())
    return summary


def prepare(summary: pd.DataFrame) -> None:
    """Validate the sample schema, three control hashes and the eight full-training predictions."""
    test = pd.read_csv(HERE / "Test.csv", float_precision="round_trip")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    assert test.ID.equals(sample.ID) and test.ID.is_unique and len(test) == 986
    assert list(sample) == ["ID", "repeat_purchase_90d"]
    folder = HERE / "kaggle"
    folder.mkdir(exist_ok=True)
    records = []
    for version, names in CASES.items():
        desc = {"V120": "all 17 features", "V121": "V119 + gap MAD",
                "V122": "V113 + ticket MAD", "V123": "V119 + median gap and ratio",
                "V124": "V119 + recent gap trend"}.get(version, version)
        t = summary.loc[version, "threshold"]
        assert test[version].between(0, 1).all()
        result = sample.assign(repeat_purchase_90d=(test[version] >= t).astype(int))
        file = f"ATI_Group_10_Version{version[1:]}.csv"
        raw = result.to_csv(index=False, lineterminator="\r\n").encode()
        digest = hashlib.sha256(raw).hexdigest()
        if version not in NEW:
            source = {"V98": "r15", "V113": "r17", "V119": "r18"}[version]
            previous = pd.read_csv(HERE.parent / source / "scores.csv").set_index("file")
            assert digest == previous.loc[file, "sha256"]
        else:
            (folder / file).write_bytes(raw)
            assert pd.read_csv(folder / file).equals(result)
        records.append(dict(version=version, file=file, positives=int(result.repeat_purchase_90d.sum()),
                            message=f"R19 HGB V98 | {desc} | threshold {t} | 5 folds gap 90d | experimental",
                            sha256=digest))
    files = pd.DataFrame(records)
    print(files[["version", "positives"]].to_string(index=False))
    files[files.version.isin(NEW)].to_csv(HERE / "manifest.csv", index=False)
    if (HERE / "scores.csv").exists():
        public = pd.read_csv(HERE / "scores.csv")
        runs = files.merge(public, on=["file", "sha256"], validate="one_to_one")
        assert len(runs) == len(CASES) and runs.ref.is_unique
        runs = runs.set_index("version")
        combined = summary.join(runs[["public_score", "positives", "ref"]])
        combined.to_csv(HERE / "comparacao_kaggle.csv")


if __name__ == "__main__":
    prepare(evaluate())
