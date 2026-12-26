"""Four-class out-of-fold evaluation with paired whole-well resampling."""

from pathlib import Path

import numpy as np
import pandas as pd


CLASSES = ["L113", "L112", "L111", "WF"]
METRICS = ["accuracy_pct", "macro_f1", "equal_well_f1"] + [c + "_f1" for c in CLASSES]
PRIMARY = ["HGB", "TT", "HTTE"]
WINDOWS = ["TT_1", "TT_5", "TT_15", "TT", "TT_shuffle", "HGB", "HGB_flat"]
META = ["row_id", "well", "md", "label", "fold"]


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def _scores(cm, well_f1=None):
    tp = cm.diagonal(axis1=-2, axis2=-1)
    support = cm.sum(axis=-1)
    f1 = _ratio(2 * tp, support + cm.sum(axis=-2))
    accuracy = 100 * tp.sum(axis=-1) / support.sum(axis=-1)
    if well_f1 is None:
        well_f1 = (f1 * (support > 0)).sum(-1) / (support > 0).sum(-1)
    return np.concatenate([np.stack([accuracy, f1.mean(-1), well_f1], axis=-1), f1], axis=-1)


def _summary(frame):
    grouped = frame.groupby("model", sort=False)
    summary = grouped[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{'sd' if s == 'std' else s}" for m, s in summary.columns]
    summary.insert(0, "n_seeds", grouped.size())
    return summary.reset_index()


def _paired(by_seed, by_draw, wells, primary):
    cols = ["target", "reference", "n_seeds", "metric", "difference", "ci_low", "ci_high",
            "unit", "wtl_unit", "wins", "ties", "losses"]
    pairs = [("HTTE", b) for b in PRIMARY[:2]] if primary else [
        ("TT", "TT_1"), ("TT", "TT_5"), ("TT", "TT_15"), ("TT", "TT_shuffle"),
        ("HGB_flat", "HGB")]
    rows = []
    for target, ref in pairs:
        candidates = [2026] if primary or target == "HGB_flat" else range(2026, 2036)
        seeds = [s for s in candidates if (target, s) in by_draw and (ref, s) in by_draw]
        if not seeds:
            continue
        delta = np.array([by_seed[target, s] - by_seed[ref, s] for s in seeds])
        boot = np.mean([by_draw[target, s] - by_draw[ref, s] for s in seeds], axis=0)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for j, metric in enumerate(METRICS[:3] if primary else METRICS):
            wtl = [None] * 4
            if not primary or j == 2:
                diff = wells[target][:, j] - wells[ref][:, j] if primary else delta[:, j]
                tol = 1e-10 if j == 0 else 1e-12
                wtl = ["well" if primary else "seed", (diff > tol).sum(),
                       (np.abs(diff) <= tol).sum(), (diff < -tol).sum()]
            rows.append([target, ref, len(seeds), metric, delta[:, j].mean(), lo[j], hi[j],
                         "pp" if j == 0 else "0-1", *wtl])
    return pd.DataFrame(rows, columns=cols).astype({k: "Int64" for k in cols[-3:]})


def _fusion(out, meta, y, wid, weights, pred, margins):
    joint = ["both_correct", "HGB_only", "TT_only", "both_wrong_same", "both_wrong_different"]
    details = meta.copy()
    for model in pred:
        details[model + "_prediction"] = np.take(CLASSES, pred[model])
        details[model + "_margin"] = margins[model]
    rows, changes = [], []
    n = weights.shape[1]

    def counts(mask):
        return np.bincount(wid[mask], minlength=n)

    if all(m in pred for m in PRIMARY):
        h, t, f = [pred[m] for m in PRIMARY]
        group = np.select([(h == y) & (t == y), h == y, t == y, h == t], joint[:4], default=joint[4])
        details["outcome"] = group
        for name in joint:
            mask = group == name
            rows.append([name, mask.sum(), (mask & (f == y)).sum(),
                         *np.bincount(y[mask], minlength=4)])
    if "HTTE" in pred:
        ensemble = pred["HTTE"]
        for branch in ["HGB", "TT"]:
            if branch not in pred:
                continue
            base = pred[branch]
            for j, label in enumerate(CLASSES):
                actual = y == j
                total = actual.sum()
                corrected = actual & (base != j) & (ensemble == j)
                introduced = actual & (base == j) & (ensemble != j)
                fp_change = ((~actual) & (ensemble == j)).sum() - ((~actual) & (base == j)).sum()
                denom = weights @ counts(actual)
                row = [branch, label, total, corrected.sum() - introduced.sum(), fp_change]
                for mask in [corrected, introduced]:
                    valid = denom > 0
                    rate = 100 * (weights @ counts(mask))[valid] / denom[valid]
                    ci = np.percentile(rate, [2.5, 97.5]) if rate.size else [np.nan, np.nan]
                    row.extend([mask.sum(), 100 * mask.sum() / total if total else np.nan, *ci])
                changes.append(row)
    details.to_csv(out / "probability_margins.csv", index=False)
    pd.DataFrame(rows, columns=["outcome", "samples", "HTTE_correct", *CLASSES]).to_csv(
        out / "joint_outcomes.csv", index=False)
    columns = ["branch", "label", "support", "delta_tp", "delta_fp"]
    columns += [m + suffix for m in ("corrected", "newly_incorrect")
                for suffix in ("", "_pct", "_ci_low_pct", "_ci_high_pct")]
    pd.DataFrame(changes, columns=columns).to_csv(out / "fusion_changes.csv", index=False)


def evaluate(pred, out, draws):
    """Write scores for available models. Each model and seed must cover the same held-out rows."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if pred.empty or draws < 1 or pred[META + ["model", "seed"]].isna().any().any():
        raise ValueError("Expected nonempty predictions, complete metadata and at least one bootstrap draw.")
    keys = ["well", "row_id"]
    groups = pred.groupby(["model", "seed"], sort=False, observed=True)
    meta = next(iter(groups))[1][META].sort_values(keys).reset_index(drop=True)
    if meta.duplicated(keys).any() or meta.groupby("well", observed=True).fold.nunique().max() > 1:
        raise ValueError("Duplicate rows or a well assigned to multiple test folds.")
    wid, wells = pd.factorize(meta.well, sort=True)
    y = pd.Categorical(meta.label, categories=CLASSES).codes.astype(int)
    if (y < 0).any():
        raise ValueError(f"Labels must be drawn from {CLASSES}.")
    n = len(wells)
    samples = np.random.default_rng(20261028).integers(0, n, (draws, n))
    weights = np.zeros((draws, n))
    np.add.at(weights, (np.arange(draws)[:, None], samples), 1)
    by_seed, by_draw, within, labels, margins = {}, {}, {}, {}, {}
    confusion, classes, well_rows = [], [], []
    for (model, seed), group in groups:
        group = group.sort_values(keys).reset_index(drop=True)
        if not group[META].equals(meta):
            raise ValueError(f"Unpaired held-out rows for {model}, seed {seed}.")
        prob = group[CLASSES].to_numpy(dtype=float, copy=True)
        if not np.isfinite(prob).all() or (prob < 0).any() or not np.allclose(prob.sum(1), 1):
            raise ValueError(f"Invalid probabilities for {model}, seed {seed}.")
        hard = prob.argmax(1)
        cube = np.bincount(16 * wid + 4 * y + hard, minlength=16 * n).reshape(n, 4, 4)
        cm = cube.sum(0)
        scores = _scores(cube)
        by_seed[model, seed] = _scores(cm, scores[:, 2].mean())
        if (model in PRIMARY and seed == 2026) or (model in WINDOWS and 2026 <= seed <= 2035):
            boot_cm = (weights @ cube.reshape(n, 16)).reshape(draws, 4, 4)
            by_draw[model, seed] = _scores(boot_cm, weights @ scores[:, 2] / n)
        if seed != 2026:
            continue
        within[model] = scores
        if model in PRIMARY:
            labels[model] = hard
            idx = (np.arange(len(y)), y)
            true_prob = prob[idx]
            prob[idx] = -np.inf
            margins[model] = true_prob - prob.max(1)
        for k, well in enumerate(wells):
            well_rows.append([model, seed, well, cube[k].sum(), *scores[k]])
        for j, reference in enumerate(CLASSES):
            support, predicted, tp = cm[j].sum(), cm[:, j].sum(), cm[j, j]
            classes.append([model, seed, reference, support, tp, predicted - tp, support - tp,
                            _ratio(tp, predicted).item(), _ratio(tp, support).item(),
                            by_seed[model, seed][3 + j]])
            for k, output in enumerate(CLASSES):
                confusion.append([model, seed, reference, output, cm[j, k],
                                  100 * cm[j, k] / support if support else np.nan])
    scores = pd.DataFrame([[*key, *value] for key, value in by_seed.items()],
                          columns=["model", "seed", *METRICS]).sort_values(["model", "seed"])
    window = scores.model.isin(WINDOWS) & scores.seed.between(2026, 2035)
    window &= ~scores.model.isin(["HGB", "HGB_flat"]) | scores.seed.eq(2026)
    results = {
        "metrics_by_seed": scores,
        "metrics_five_seeds": _summary(scores[scores.seed.between(2026, 2030)]),
        "metrics_windows": _summary(scores[window]),
        "confusion": pd.DataFrame(confusion, columns=["model", "seed", "label", "predicted", "count", "row_pct"]),
        "class_metrics": pd.DataFrame(classes, columns=["model", "seed", "label", "support", "tp", "fp", "fn",
                                                        "precision", "recall", "f1"]),
        "well_metrics": pd.DataFrame(well_rows, columns=["model", "seed", "well", "samples", *METRICS]),
        "paired_primary": _paired(by_seed, by_draw, within, True),
        "paired_windows": _paired(by_seed, by_draw, within, False),
    }
    for name, frame in results.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    _fusion(out, meta, y, wid, weights, labels, margins)

