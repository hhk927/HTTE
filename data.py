from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ELEMENTS = "Na Mg Al Si P S Cl K Ca Ti V Cr Mn Fe Co Ni Cu As Rb Sr Y Zr Nb Mo Ag Cd In Sn W Pb Th U".split()
RATIOS = (
    "Ca/Si Ca/Al Si/Al Ca/Mg Mg/Ca Fe/S Fe/Ca Sr/Ca K/Al Ti/Al Zr/Al Rb/K P/Ca Mn/Fe U/Th "
    "Cl/Na Ni/Co Cu/Fe Ca/(Al+Si) (Ca+Mg+Sr)/(Al+Si+K+Ti)"
).split()
FEATURES = ELEMENTS + RATIOS + ["GR"]
CLASSES = ["L113", "L112", "L111", "WF"]
SCHEMA = {
    "elements": ["well", "md"] + ELEMENTS,
    "gamma": ["well", "md", "GR"],
    "layers": ["well", "top_md", "bottom_md", "label"],
}


def read_tables(source):
    source = Path(source)
    if source.is_dir():
        tables = {key: pd.read_csv(source / f"{key}.csv", dtype={"well": str}) for key in SCHEMA}
    elif source.is_file() and source.suffix == ".sqlite":
        db = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            tables = {key: pd.read_sql_query(f'SELECT * FROM "{key}"', db) for key in SCHEMA}
        finally:
            db.close()
    else:
        raise ValueError("Input must be a directory with three CSV files or an existing .sqlite database.")
    for key, cols in SCHEMA.items():
        df = tables[key]
        missing = set(cols) - set(df)
        if missing:
            raise ValueError(f"{key} missing columns: {sorted(missing)}")
        if df.well.isna().any() or df.well.astype(str).str.strip().eq("").any():
            raise ValueError(f"{key} contains missing well identifiers.")
        df["well"] = df.well.astype(str)
        for col in set(cols) - {"well", "label"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if not tables["layers"].label.isin(CLASSES).all():
        raise ValueError(f"Every interval must use one of {CLASSES}. Omit unlabeled intervals.")
    return tables


def align_well(elements, gamma, layers):
    e = elements[np.isfinite(elements.md)].sort_values("md", kind="stable").drop_duplicates("md", keep=False)
    md = e.md.to_numpy(float)
    if not len(md):
        raise ValueError("No unique XRF depths remain.")
    step = np.diff(md)
    limit = max(5., 5 * np.median(step)) if step.size else 5.
    start = np.r_[True, step > limit]
    raw = e[ELEMENTS].to_numpy(np.float32, copy=True)
    raw[~np.isfinite(raw) | (raw < 0) | (raw > 100)] = np.nan
    raw = pd.DataFrame(raw).groupby(start.cumsum()).ffill().to_numpy(np.float32)
    g = gamma.loc[np.isfinite(gamma.md) & np.isfinite(gamma.GR) & (gamma.GR >= 0), ["md", "GR"]]
    g = g.drop_duplicates().drop_duplicates("md", keep=False).sort_values("md")
    gx, gv = g.md.to_numpy(float), g.GR.to_numpy(np.float32)
    idx = np.searchsorted(gx, md, side="right") - 1
    valid = np.flatnonzero(idx >= 0)
    valid = valid[md[valid] - gx[idx[valid]] <= 2.]
    gr = np.full(len(md), np.nan, np.float32)
    gr[valid] = gv[idx[valid]]
    base = np.column_stack((raw, gr))
    ready = np.isfinite(base).all(axis=1)
    targets = np.full(len(md), -1, dtype=int)
    hits = np.zeros(len(md), dtype=int)
    for rec in layers.itertuples():
        if not np.isfinite([rec.top_md, rec.bottom_md]).all() or rec.top_md >= rec.bottom_md:
            raise ValueError("Layer intervals require finite top_md < bottom_md.")
        inside = (md >= rec.top_md) & (md < rec.bottom_md)
        hits[inside] += 1
        targets[inside] = CLASSES.index(rec.label)
    targets[hits != 1] = -1
    keep = np.flatnonzero(ready)
    if not len(keep) or not (targets[keep] >= 0).any():
        raise ValueError("No valid labeled endpoint after alignment.")
    reset = start[keep] | np.r_[True, np.diff(keep) != 1]
    rank = np.arange(len(keep))
    first = np.maximum.accumulate(rank * reset)
    windows = np.maximum(rank[:, None] - np.arange(30, -1, -1), first[:, None])
    return md[keep], base[keep], targets[keep], windows


def features(base, limits=None):
    z = base[:, :32].astype(np.float64)

    def total(side):
        return z[:, [ELEMENTS.index(v) for v in side.strip("()").split("+")]].sum(axis=1)

    r = []
    for name in RATIOS:
        num, den = name.split("/")
        r.append(np.log1p(np.clip(total(num) / (total(den) + 1e-6), 0, 100)))
    gr = base[:, 32] if limits is None else np.clip(base[:, 32], *limits)
    return np.column_stack((z, *r, gr)).astype(np.float32)


def prepare(source):
    tables = read_tables(source)
    arrays, windows, records = [], [], []
    offset = 0
    for well, elements in tables["elements"].groupby("well", sort=True):
        gr, intervals = [tables[k].loc[tables[k].well == well] for k in ("gamma", "layers")]
        try:
            md, base, y, win = align_well(elements, gr, intervals)
        except ValueError as exc:
            raise ValueError(f"Well {well}: {exc}") from exc
        pos = np.flatnonzero(y >= 0)
        arrays.append(base)
        windows.append(win[pos] + offset)
        row_ids = offset + pos
        if "row_id" in elements.columns:
            unique = elements.drop_duplicates("md", keep=False).set_index("md")
            custom = pd.to_numeric(unique.loc[md[pos], "row_id"], errors="coerce").to_numpy(float)
            if not np.isfinite(custom).all() or (custom < 0).any() or (custom % 1).any() or (custom > 2**53).any():
                raise ValueError("Supply exact non-negative row_id integers for every labeled endpoint.")
            row_ids = custom.astype(np.int64)
        records.append(pd.DataFrame({
            "well": well, "md": md[pos], "row_id": row_ids,
            "label": np.array(CLASSES)[y[pos]], "padding": (np.diff(win[pos], axis=1) == 0).sum(1),
        }))
        offset += len(md)
    if not arrays:
        raise ValueError("No XRF rows.")
    meta = pd.concat(records, ignore_index=True)
    if not meta.row_id.is_unique:
        raise ValueError("The row_id column must be globally unique across labeled endpoints.")
    return np.vstack(arrays), np.vstack(windows), meta


def folds(meta):
    wells = np.array(sorted(meta.well.unique()))
    if len(wells) < 4:
        raise ValueError("Four-fold evaluation requires at least four wells.")
    np.random.default_rng(20261021).shuffle(wells)
    for k, test_wells in enumerate(np.array_split(wells, 4)):
        pool = np.setdiff1d(wells, test_wells)
        np.random.default_rng(20261121 + k).shuffle(pool)
        cut = int(np.ceil(.2 * len(pool)))
        tr, va, te = [np.flatnonzero(meta.well.isin(w)) for w in (pool[cut:], pool[:cut], test_wells)]
        if set(meta.label.iloc[tr]) != set(CLASSES):
            raise ValueError(f"Fold {k} lacks at least one training class.")
        yield k, tr, va, te


def transform(base, win, train):
    fit_rows = np.unique(win[train])
    limits = np.quantile(base[fit_rows, 32], [.03, .97])
    f = features(base, limits)
    scaler = StandardScaler().fit(f[fit_rows])
    scaled = scaler.transform(f).astype(np.float32)
    settings = {"gr_clip": limits.tolist(), "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(), "unique_fit_rows": len(fit_rows)}
    return scaled[win], settings


def permute_history(windows, row_ids):
    slots = np.stack([np.random.default_rng([20261127, int(i)]).permutation(30) for i in row_ids])
    result = windows.copy()
    result[:, :-1] = windows[np.arange(len(slots))[:, None], slots]
    return result
