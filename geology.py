import warnings

import numpy as np
import pandas as pd

from data import CLASSES, FEATURES, features, folds


def contrasts(base, wins, meta, out, draws, local):
    wells = sorted(meta.well.unique())
    n = len(wells)
    take = np.random.default_rng(20261028).integers(0, n, size=(draws, n))
    data = meta[["well", "label", "row_id"]].copy()
    data[FEATURES] = features(base)[wins[:, -1]]
    sets = {"all": data}
    if local is not None:
        sets["explained"] = data.loc[data.row_id.isin(local.row_id)]
    results = []
    for name, frame in sets.items():
        table = frame.groupby(["well", "label"])[FEATURES].median()
        table.to_csv(out / f"well_layer_medians_{name}.csv")
        for ratio in ["K/Al", "Ni/Co", "Fe/Ca", "Mn/Fe", "P/Ca", "Fe/S"]:
            by_label = table[ratio].unstack().reindex(index=wells, columns=CLASSES)
            for upper, lower in zip(CLASSES[:-1], CLASSES[1:]):
                delta = (by_label[lower] - by_label[upper]).dropna()
                if delta.empty:
                    continue
                sample = delta.reindex(wells).to_numpy()[take]
                valid = np.isfinite(sample).sum(axis=1)
                means = np.nansum(sample, axis=1)[valid > 0] / valid[valid > 0]
                lo, hi = np.quantile(means, [.025, .975]) if len(means) else (np.nan, np.nan)
                results.append([name, lower, upper, ratio, len(delta), (delta > 0).sum(),
                                (delta < 0).sum(), delta.mean(), lo, hi])
    pd.DataFrame(results, columns=["subset", "lower", "upper", "ratio", "n_wells", "n_positive",
                                   "n_negative", "mean_difference", "low", "high"]).to_csv(
        out / "ratio_contrasts.csv", index=False)


def local_fit(x, y, well, support, grid):
    result = np.full((len(grid), y.shape[1]), np.nan)
    if len(x) < 60 or len(set(support)) < 12 or len(np.unique(x)) < 15:
        return result
    _, ids, counts = np.unique(well, return_counts=True, return_inverse=True)
    k = int(np.ceil(.6 * len(x))) - 1
    for j, target in enumerate(grid):
        dist = np.abs(x - target)
        radius = np.partition(dist, k)[k]
        use = dist < radius
        if radius <= 0 or use.sum() < 20 or len(set(support[use])) < 8:
            continue
        u = (x - target) / radius
        w = np.maximum(1 - np.abs(u) ** 3, 0) ** 3 / counts[ids]
        s0, s1, s2 = w.sum(), w @ u, w @ (u ** 2)
        den = s0 * s2 - s1 ** 2
        if den > 1e-14:
            result[j] = (s2 * (w @ y) - s1 * ((w * u) @ y)) / den
    return result


def curves(base, wins, meta, local, out, reps):
    points = local.drop_duplicates("row_id").sort_values("row_id")
    selected = meta.set_index("row_id").index.get_indexer(points.row_id)
    windows = features(base)[wins[selected]]
    for fold, train, _, _ in folds(meta):
        rows = points.fold.to_numpy() == fold
        limits = np.quantile(base[np.unique(wins[train]), 32], [.03, .97])
        windows[rows, :, -1] = np.clip(windows[rows, :, -1], *limits)
    med = pd.DataFrame(np.median(windows, axis=1), columns=FEATURES)
    med.insert(0, "row_id", points.row_id.to_numpy())
    med.to_csv(out / "window_medians.csv", index=False)
    if not reps or len(points) < 60 or points.well.nunique() < 12:
        return
    wells = points.well.to_numpy()
    blocks = [sorted(f.well.unique()) for _, f in points.groupby("fold")]
    indices = {w: np.flatnonzero(wells == w) for w in np.unique(wells)}
    rng = np.random.default_rng(20261106)
    samples = []
    for _ in range(reps):
        choices = np.concatenate([rng.choice(ws, len(ws), replace=True) for ws in blocks])
        rows = [indices[w] for w in choices]
        samples.append((np.concatenate(rows), np.repeat(np.arange(len(rows)), list(map(len, rows)))))
    fits = []
    for a, b in [("Ni", "Ni/Co"), ("Ni/Co", "GR"), ("Al", "K"), ("K", "Fe")]:
        pair = local[(local["first"] == a) & (local["second"] == b)]
        y = pair.pivot(index="row_id", columns="output_class", values="value").loc[points.row_id, CLASSES]
        y = y.to_numpy()
        x = med[a].to_numpy()
        grid = np.linspace(*np.quantile(x, [.02, .98]), 65)
        fit = local_fit(x, y, wells, wells, grid)
        boot = np.stack([local_fit(x[i], y[i], copies, wells[i], grid) for i, copies in samples])
        counts = np.isfinite(boot).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ci = np.nanquantile(boot, [.025, .975], axis=0)
        ci[:, (counts < .9 * reps) | ~np.isfinite(fit)] = np.nan
        for c, name in enumerate(CLASSES):
            for j, value in enumerate(grid):
                fits.append([a, b, name, value, fit[j, c], *ci[:, j, c], counts[j, c]])
    pd.DataFrame(fits, columns=["first", "second", "output_class", "x", "J", "low", "high",
                                "n_valid"]).to_csv(out / "local_trends.csv", index=False)
