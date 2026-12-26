import argparse
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from data import CLASSES, ELEMENTS, SCHEMA, read_tables


def create(folder, n_wells=16, seed=7103):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if n_wells < 4:
        raise ValueError("Use at least four wells.")
    if any((folder / f"{key}.csv").exists() for key in SCHEMA):
        raise FileExistsError("Choose a new directory. Existing tables will not be overwritten.")
    rng = np.random.default_rng(seed)
    scale = np.array([.9, 1.3, 6., 20., .09, 1.1, .35, 2., 4., .5, .02, .01, .07, 3.,
                      .002, .006, .005, .002, .009, .05, .002, .01, .001, .0015, .0001,
                      .0002, .0001, .001, .0008, .003, .001, .0007])
    patterns = rng.normal(0, .16, (4, 32))
    patterns[0] = .75 * patterns[1] + .25 * patterns[0]
    patterns[3] = .55 * patterns[2] + .45 * patterns[3]
    patterns[:, 8] += [-.22, -.16, .0, .6]
    patterns[:, 15] += [-.25, .0, .48, -.15]
    patterns[:, 2] += [.32, .28, -.25, -.62]
    elements, gamma, zones = [], [], []
    for n in range(n_wells):
        well = f"SYN-{n + 1:03d}"
        t = np.arange(96)
        depth = 100. + t.astype(float)
        if n % 4 == 0:
            depth[55:] += 8
        edges = np.array([3, 14, 47, 83, 96])
        edges[1:-1] += rng.integers(-3, 4, 3)
        y = np.searchsorted(edges[1:-1], t, side="right")
        smooth = np.column_stack([np.convolve(np.pad(patterns[y, j], 2, mode="edge"),
                                               [.1, .2, .4, .2, .1], mode="valid") for j in range(32)])
        drift = np.sin(t[:, None] / 8 + rng.normal(size=32)) * .09
        vals = scale * np.exp(smooth + drift + rng.normal(0, .15, 32) + rng.normal(0, .2, (96, 32)))
        vals[rng.random(vals.shape) < .004] = np.nan
        vals[0] = scale
        vals[55] = scale
        e = pd.DataFrame(vals, columns=ELEMENTS)
        e.insert(0, "md", depth)
        e.insert(0, "well", well)
        if n == 0:
            e = pd.concat([e, e.iloc[[24]]], ignore_index=True)
        elements.append(e)
        gx = np.arange(99.75, depth[-1] + .5, .5)
        field = np.array([70., 84., 131., 112.])[y] + 10 * np.cos(t / 8) + rng.normal(0, 14.)
        gv = np.maximum(0., np.interp(gx, depth, field) + rng.normal(0, 9., len(gx)))
        h = pd.DataFrame({"well": well, "md": gx, "GR": gv})
        if n == 1:
            h = h.loc[~h.md.between(126, 130)]
        gamma.append(h)
        boundary = np.r_[depth, depth[-1] + 1.][edges]
        for j, name in enumerate(CLASSES):
            zones.append((well, boundary[j], boundary[j + 1], name))
    tables = [pd.concat(elements), pd.concat(gamma), pd.DataFrame(zones, columns=SCHEMA["layers"])]
    for name, df in zip(SCHEMA, tables):
        df.to_csv(folder / f"{name}.csv", index=False, float_format="%.9g", lineterminator="\n")
    print(f"Created synthetic CSVs for {n_wells} wells in {folder}")


def to_sqlite(folder, destination):
    tables = read_tables(folder)
    if destination.exists():
        raise FileExistsError("Choose a new database path.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(destination)
    try:
        for name, table in tables.items():
            table.to_sql(name, db, index=False)
            field = "top_md" if name == "layers" else "md"
            db.execute(f"CREATE INDEX idx_{name} ON {name}(well, {field})")
        db.commit()
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate independent synthetic well logs.")
    p.add_argument("--out", type=Path, default=Path("synthetic_example"))
    p.add_argument("--wells", type=int, default=16)
    p.add_argument("--seed", type=int, default=7103)
    p.add_argument("--sqlite", action="store_true", help="Also build synthetic.sqlite in the new directory.")
    args = p.parse_args()
    create(args.out, args.wells, args.seed)
    if args.sqlite:
        to_sqlite(args.out, args.out / "synthetic.sqlite")
