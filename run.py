import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_limits

from data import CLASSES, FEATURES, folds, permute_history, prepare, transform
from explain import explain_fold, summarize
from metrics import evaluate
from models import fit_net, fit_tree, predict_net

HERE = Path(__file__).resolve().parent


def run(args):
    started = perf_counter()
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    demo = args.mode == "demo"
    replace = args.protocol in ("all", "replacements")
    window = args.protocol in ("all", "windows")
    explain = args.explain if args.explain else ("quick" if demo else "full")
    draws = args.draws if args.draws is not None else (100 if demo else 5000)
    if draws < 1:
        raise ValueError("Bootstrap draws must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Retry with --device cpu.")
    base, wins, meta = prepare(args.input)
    y = pd.Categorical(meta.label, categories=CLASSES).codes.astype(np.int64)
    fold_list = list(folds(meta))
    if explain == "full" and any(meta.well.iloc[tr].nunique() < 8 for _, tr, _, _ in fold_list):
        raise ValueError("Full explanations require eight distinct training wells in each fold.")
    out.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out / "endpoints.csv", index=False)
    n_seeds = 1 if demo else (10 if window else (5 if replace else 1))
    config = dict(mode=args.mode, protocol=args.protocol, device=args.device, explain=explain,
                  bootstrap_draws=draws, wells=meta.well.nunique(), labeled_points=len(meta),
                  synthetic_ids=bool(meta.well.str.startswith("SYN-").all()),
                  seeds=list(range(2026, 2026 + n_seeds)), inputs=FEATURES, classes=CLASSES,
                  python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                  sklearn=sklearn.__version__, torch=torch.__version__, folds=[])
    all_frames, explanations, fits = [], [], []
    print(f"{args.mode}, {args.protocol}, {args.device}: {len(meta)} points, {config['wells']} wells")
    for fold, train, val, test in fold_list:
        print(f"Fold {fold + 1}/4", flush=True)
        x, scaler = transform(base, wins, train)
        settings = {k: sorted(meta.well.iloc[idx].unique().tolist())
                    for k, idx in (("train", train), ("validation", val), ("test", test))}
        choices = {}
        config["folds"].append(dict(roles=settings, preprocessing=scaler, trees=choices))
        current = x[:, -1]
        test_info = meta.iloc[test][["row_id", "well", "md", "label"]].reset_index(drop=True)

        def collect(name, proba, seed):
            frame = test_info.assign(fold=fold, model=name, seed=seed)
            frame[CLASSES] = proba
            all_frames.append(frame)

        def tree(name, matrix, seed):
            t = perf_counter()
            kind = "HGB" if name == "HGB_flat" else name
            model, choice = fit_tree(kind, matrix, y, train, val, seed, fold, demo, choices.get(name))
            fits.append([fold, name, seed, perf_counter() - t, None, None, None])
            choices[name] = choice
            return model, np.asarray(model.predict_proba(matrix[test]), dtype=np.float32)

        def network(name, sequence, seed):
            t = perf_counter()
            kind = "TT" if name.startswith("TT_") else name
            net = fit_net(kind, sequence, y, train, val, seed, fold, args.device, demo)
            fits.append([fold, name, seed, perf_counter() - t, net.best_epoch, net.epochs_run, net.best_score])
            return net, predict_net(net, sequence[test])

        hgb, ph = tree("HGB", current, 2026)
        if window:
            _, pf = tree("HGB_flat", x.reshape(len(x), -1), 2026)
            collect("HGB_flat", pf, 2026)
            shuffled = permute_history(x, meta.row_id.to_numpy())
        for seed in config["seeds"]:
            tt, ps = network("TT", x, seed)
            collect("TT", ps, seed)
            if seed == 2026 or (replace and seed < 2031):
                collect("HGB", ph, seed)
                collect("HTTE", (ph + ps) / 2, seed)
            if seed == 2026 and explain != "off":
                def predict(z):
                    return (hgb.predict_proba(z[:, -1]).astype(np.float32) + predict_net(tt, z)) / 2

                explanations.append(explain_fold(predict, x, meta, train, test, fold, explain == "quick"))
            if replace and seed < 2031:
                for kind in ("DT", "RF", "XGBoost", "CatBoost"):
                    _, p = tree(kind, current, seed)
                    collect(kind, p, seed)
                    collect(kind + "+TT", (p + ps) / 2, seed)
                for kind in ("TCN", "Transformer", "BiGRU", "BiLSTM", "TCN4", "Transformer3"):
                    _, p = network(kind, x, seed)
                    collect(kind, p, seed)
                    collect("HGB+" + kind, (ph + p) / 2, seed)
            if window:
                for length in (1, 5, 15):
                    name = f"TT_{length}"
                    _, p = network(name, x[:, -length:], seed)
                    collect(name, p, seed)
                _, p = network("TT_shuffle", shuffled, seed)
                collect("TT_shuffle", p, seed)
    predictions = pd.concat(all_frames, ignore_index=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(fits, columns=["fold", "model", "seed", "fit_seconds", "selected_epoch",
                                "epochs_run", "selection_score"]).to_csv(out / "fits.csv", index=False)
    evaluate(predictions, out, draws)
    if explanations:
        local = pd.concat(explanations, ignore_index=True)
        summarize(local, out, draws)
        config["explanation_windows"] = local.row_id.nunique()
    from geology import contrasts, curves
    contrasts(base, wins, meta, out, draws, local if explanations else None)
    if explanations:
        curves(base, wins, meta, local, out, 0 if demo else 500)
    config["seconds"] = round(perf_counter() - started, 3)
    (out / "run.json").write_text(json.dumps(config, indent=2, allow_nan=False), encoding="utf-8")
    summary = pd.read_csv(out / "metrics_by_seed.csv")
    print(summary.loc[(summary.seed == 2026) & summary.model.isin(["HGB", "TT", "HTTE"])].to_string(index=False))
    print(f"Results in {out} after {config['seconds']} s")


def parser():
    p = argparse.ArgumentParser(description="Evaluate HTTE with four well-disjoint folds.")
    p.add_argument("--input", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--mode", choices=["demo", "study"], default="demo")
    p.add_argument("--protocol", choices=["primary", "windows", "replacements", "all"], default="primary")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--explain", choices=["off", "quick", "full"])
    p.add_argument("--draws", type=int)
    return p


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(parser().parse_args())
