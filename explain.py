"""Probability-scale Shapley contributions and Shapley interaction indices."""

from hashlib import sha256
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from data import FEATURES


CLASSES = ("L113", "L112", "L111", "WF")
GROUPS = ("current_elements", "history_elements", "current_ratios",
          "history_ratios", "current_GR", "history_GR")
GROUP_INDEX = np.empty((31, 53), dtype=int)
GROUP_INDEX[-1] = [0] * 32 + [2] * 20 + [4]
GROUP_INDEX[:-1] = GROUP_INDEX[-1] + 1
GROUP_PAIRS = tuple(combinations(range(6), 2))
SEED = 20261102


def _pairs():
    pairs = list(combinations(("Al", "K", "Fe", "Ca", "P", "Mn", "GR"), 2))
    for ratio in ("Fe/S", "Ni/Co", "K/Al", "Fe/Ca", "Mn/Fe", "P/Ca"):
        pairs.extend((element, ratio) for element in ratio.split("/"))
    pairs.extend([("Fe/S", "GR"), ("Ni/Co", "GR"), ("Fe/S", "Ni/Co"),
                  ("K/Al", "Ni/Co")])
    return tuple(tuple(sorted((FEATURES.index(a), FEATURES.index(b)))) for a, b in pairs)


FEATURE_PAIRS = _pairs()
EXTENDED = frozenset([25, 23, 27, 35, 36, 0, 21, 1, 8, 5, 22, 3, 10, 30, 34, 26, 6, 4, 7, 20])


def _key(salt, value):
    return sha256(f"20261026|{salt}|{value}".encode()).digest()


def _selection(meta, train, test, fold, quick):
    fit, held = meta.iloc[train], meta.iloc[test]
    if set(fit.well) & set(held.well):
        raise ValueError("A well cannot supply both backgrounds and test windows.")
    fit = fit[fit.label.isin(CLASSES)]
    held = held[held.label.isin(CLASSES)]
    salt = f"background33_{fold}"
    wells = sorted(fit.well.unique(), key=lambda w: _key(salt, w))
    n = min(2, len(wells)) if quick else 8
    if not n or len(wells) < n or held.empty:
        raise ValueError("Need labeled test windows and at least eight labeled training wells in paper mode.")

    def first(frame, name):
        return min(frame.index, key=lambda i: _key(name, frame.at[i, "row_id"]))

    backgrounds = [first(fit[fit.well == w], salt) for w in wells[:n]]
    if quick:
        return backgrounds, [first(held, "sample")]
    chosen = set()
    for _, rows in held.groupby(["well", "label"], observed=True):
        distance = (rows.md - rows.md.median()).abs()
        nearest = rows[distance == distance.min()].sort_values("row_id")
        chosen.add(nearest.index[0])
        if fold in (1, 3):
            chosen.add(first(rows, "sample"))
    return backgrounds, held.loc[sorted(chosen)].sort_values(["well", "md", "row_id"]).index


def _design(quick):
    rng = np.random.default_rng(SEED)
    forward = np.stack([rng.permutation(53) for _ in range(2 if quick else 32)])
    orders = np.stack([forward, forward[:, ::-1]], axis=1).reshape(-1, 53)
    position = orders.argsort(axis=1)
    path_masks = (position[:, None, :] < np.arange(1, 53)[None, :, None]).reshape(-1, 53)

    blocks, sizes = [], []
    for index, (i, j) in enumerate(FEATURE_PAIRS):
        q = 2 if quick else (64 if index in EXTENDED else 32)
        sizes.append(q)
        rng = np.random.default_rng(SEED + 1009 * i + 9176 * j)
        others = np.array([k for k in range(53) if k not in (i, j)])
        masks = np.zeros((q, 4, 53), dtype=bool)
        for block in masks:
            count = rng.integers(0, 52)
            block[:, rng.permutation(others)[:count]] = True
        masks[:, 1, i] = masks[:, 2, j] = True
        masks[:, 3, [i, j]] = True
        blocks.append(masks.reshape(-1, 53))
    return position, path_masks, np.concatenate(blocks), np.array(sizes)


def _game(predict, target, backgrounds, masks, grouped=False):
    """Each omitted unit comes from the same background window in a hybrid."""
    n = len(backgrounds)
    step = 512 // n
    result = np.empty((len(masks), 4), dtype=float)
    for start in range(0, len(masks), step):
        m = masks[start:start + step]
        use = m[:, GROUP_INDEX] if grouped else m[:, None, :]
        mixed = np.where(use[:, None], target, backgrounds)
        p = np.asarray(predict(mixed.reshape(-1, 31, 53)), dtype=float)
        if p.shape != (len(m) * n, 4) or not np.isfinite(p).all():
            raise ValueError("predict must return a finite B x 4 array of class probabilities.")
        result[start:start + step] = p.reshape(len(m), n, 4).mean(axis=1)
    return result


def _group_interactions(game):
    scores = np.zeros((len(GROUP_PAIRS), 4))
    for k, (i, j) in enumerate(GROUP_PAIRS):
        a, b = 1 << i, 1 << j
        for s in range(64):
            if s & (a | b):
                continue
            delta = game[s | a | b] - game[s | a] - game[s | b] + game[s]
            scores[k] += delta / (5 * comb(4, s.bit_count()))
    return scores


def explain_fold(predict, X, meta, train, test, fold, quick):
    """Explain each output on identical test windows using the fold's fitted model."""
    if not meta.index.equals(pd.RangeIndex(len(meta))) or X.shape != (len(meta), 31, 53):
        raise ValueError("X must align with zero-based metadata rows and have shape (N, 31, 53).")
    bg, chosen = _selection(meta, train, test, fold, quick)
    backgrounds = X[bg]
    position, paths, pairs, q = _design(quick)
    states = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(bool)
    offsets = np.r_[0, q.cumsum()[:-1]]
    items = [("feature", f, "", len(position)) for f in FEATURES]
    items += [("feature_pair", FEATURES[i], FEATURES[j], n)
              for (i, j), n in zip(FEATURE_PAIRS, q)]
    items += [("group_pair", GROUPS[i], GROUPS[j], 64) for i, j in GROUP_PAIRS]
    template = pd.DataFrame(items, columns=["level", "first", "second", "n_draws_or_states"])
    template = template.loc[template.index.repeat(4)].reset_index(drop=True)
    template["output_class"] = np.tile(CLASSES, len(items))
    frames = []
    for idx in chosen:
        target = X[idx]
        game = _game(predict, target, backgrounds, states, grouped=True)
        group_j = _group_interactions(game)

        values = np.empty((len(position), 54, 4))
        values[:, 0], values[:, -1] = game[0], game[-1]
        values[:, 1:-1] = _game(predict, target, backgrounds, paths).reshape(-1, 52, 4)
        marginals = np.take_along_axis(np.diff(values, axis=1), position[:, :, None], axis=1)
        phi = marginals.mean(axis=0)

        v = _game(predict, target, backgrounds, pairs).reshape(-1, 4, 4)
        delta = v[:, 3] - v[:, 1] - v[:, 2] + v[:, 0]
        pair_j = np.add.reduceat(delta, offsets, axis=0) / q[:, None]
        item = template.copy()
        item["value"] = np.vstack([phi, pair_j, group_j]).ravel()
        item["baseline"] = np.tile(game[0], len(items))
        item["probability"] = np.tile(game[-1], len(items))
        item["fold"] = fold
        for col in ("row_id", "well", "md", "label"):
            item[col] = meta.at[idx, col]
        frames.append(item)
    return pd.concat(frames, ignore_index=True)


def summarize(local, out, draws):
    """Average within wells, then average and bootstrap whole wells with equal weight."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    local.to_csv(out / "shapley_local.csv", index=False)
    keys = ["level", "output_class", "first", "second"]
    data = local.assign(second=local["second"].fillna(""), magnitude=local.value.abs())
    wells = sorted(data.well.unique())
    summary = data[keys].drop_duplicates(ignore_index=True)
    columns = pd.MultiIndex.from_frame(summary)
    table = data.groupby(["well", *keys], sort=False, observed=True)[["value", "magnitude"]].mean()
    if draws:
        ids = np.random.default_rng(20261028).integers(0, len(wells), (draws, len(wells)))
        weights = np.stack([np.bincount(row, minlength=len(wells)) for row in ids]) / len(wells)
    for field, name in (("magnitude", "A"), ("value", "M")):
        matrix = table[field].unstack(keys).reindex(index=wells, columns=columns).to_numpy()
        if not np.isfinite(matrix).all():
            raise ValueError("Every contributing well must include each item and output class.")
        summary[name] = matrix.mean(axis=0)
        if draws:
            bounds = np.quantile(weights @ matrix, [0.025, 0.975], axis=0)
            summary[name + "_low"], summary[name + "_high"] = bounds
    summary["rank"] = summary.groupby(["level", "output_class"]).A.rank(
        ascending=False, method="first").astype(int)
    summary["n_wells"] = len(wells)
    summary["n_windows"] = data[["fold", "row_id"]].drop_duplicates().shape[0]
    summary.to_csv(out / "shapley_summary.csv", index=False)
    return summary
