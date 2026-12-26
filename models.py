from contextlib import nullcontext
from copy import deepcopy
from itertools import product
from math import ceil

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from torch import nn


PARAMETERS = {
    "TT": 405764, "TCN": 140804, "Transformer": 293124, "BiGRU": 470916,
    "BiLSTM": 616580, "TCN4": 305412, "Transformer3": 425604,
}


def _conv_block(width):
    return [
        nn.Conv1d(width, 128, kernel_size=5, padding=2),
        nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.25),
    ]


class TemporalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(*_conv_block(53), *_conv_block(128))
        self.proj = nn.Conv1d(53, 128, kernel_size=1)

    def forward(self, x):
        x = x.transpose(1, 2)
        return (self.net(x) + self.proj(x)).transpose(1, 2)


def _advance_legacy_initialization():
    for outputs in (3, 2, 2):
        nn.Linear(128, 64)
        nn.Linear(64, outputs)


class SequenceModel(nn.Module):
    def __init__(self, kind="TT"):
        super().__init__()
        if kind not in PARAMETERS:
            raise ValueError(f"Unknown sequence model: {kind}")
        self.kind = kind
        temporal = TemporalBlock()
        layer = nn.TransformerEncoderLayer(
            128, 4, dim_feedforward=256, dropout=0.25, activation="gelu",
            batch_first=True, norm_first=False,
        )
        transformer = nn.TransformerEncoder(layer, 2)
        norm = nn.LayerNorm(128)
        head = nn.Sequential(
            nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 4)
        )
        _advance_legacy_initialization()
        if kind == "TT":
            self.temporal = temporal
            self.transformer = transformer
        elif kind in ("TCN", "TCN4"):
            self.temporal = temporal
            if kind == "TCN4":
                for _ in range(2):
                    self.temporal.net.extend(_conv_block(128))
        elif kind in ("Transformer", "Transformer3"):
            self.proj = nn.Linear(53, 128)
            self.pos_emb = nn.Parameter(torch.empty(1, 31, 128))
            nn.init.trunc_normal_(self.pos_emb, std=0.02)
            self.encoder = transformer
            if kind == "Transformer3":
                self.encoder.layers.append(deepcopy(self.encoder.layers[0]))
                self.encoder.num_layers = 3
        else:
            rnn = nn.GRU if kind == "BiGRU" else nn.LSTM
            self.rnn = rnn(53, 128, 2, batch_first=True, bidirectional=True, dropout=0.25)
            norm = nn.LayerNorm(256)
            head[0] = nn.Linear(256, 128)
        self.norm = norm
        self.zone_head = head
        count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if count != PARAMETERS[kind]:
            raise RuntimeError(f"{kind} has {count} parameters, expected {PARAMETERS[kind]}")

    def encode(self, x):
        if self.kind == "TT":
            h = self.transformer(self.temporal(x))
        elif self.kind in ("TCN", "TCN4"):
            h = self.temporal(x)
        elif self.kind in ("Transformer", "Transformer3"):
            h = self.encoder(self.proj(x) + self.pos_emb[:, :x.size(1)])
        else:
            h, _ = self.rnn(x)
        return self.norm(0.65 * h[:, -1] + 0.35 * h.mean(dim=1))

    def forward(self, x):
        return self.zone_head(self.encode(x))


def _split(X, y, train, val, fold):
    train, val, y = np.asarray(train), np.asarray(val), np.asarray(y)
    if fold not in range(4) or y.shape != (len(X),):
        raise ValueError("Expected one label per row and a zero-based fold in 0..3")
    for rows in (train, val):
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
                or rows.min() < 0 or rows.max() >= len(X)):
            raise ValueError("Expected nonempty arrays of valid row positions")
    if np.intersect1d(train, val).size:
        raise ValueError("Training and validation rows overlap")
    if not np.array_equal(np.unique(y[train]), np.arange(4)):
        raise ValueError("The training split must contain all four labels (0..3)")
    if not np.isin(y[val], np.arange(4)).all():
        raise ValueError("Validation labels must be integers in 0..3")
    return train, val, y


def _score(y, probabilities):
    counts = np.bincount(
        4 * y.astype(np.int64) + probabilities.argmax(axis=1), minlength=16
    ).reshape(4, 4)
    total = counts.sum(axis=0) + counts.sum(axis=1)
    f1 = np.divide(2 * counts.diagonal(), total, out=np.zeros(4), where=total > 0)
    return float(0.5 * (f1.mean() + f1[3]))


def _autocast(device):
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _sequence_input(X):
    if X.ndim != 3 or not 1 <= X.shape[1] <= 31 or X.shape[2] != 53:
        raise ValueError("Expected sequences with shape (N, 1..31, 53)")


@torch.inference_mode()
def predict_net(model, X):
    _sequence_input(X)
    model.eval()
    device = next(model.parameters()).device
    probabilities = np.empty((len(X), 4), dtype=np.float32)
    batch = 1024 if device.type == "cuda" else 256
    for start in range(0, len(X), batch):
        block = np.ascontiguousarray(X[start:start + batch], dtype=np.float32)
        inputs = torch.as_tensor(block, device=device)
        with _autocast(device):
            logits = model(inputs)
        probabilities[start:start + batch] = logits.float().softmax(1).cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Non-finite sequence probabilities")
    return probabilities


def fit_net(kind, X, y, train, val, seed, fold, device, quick):
    _sequence_input(X)
    train, val, y = _split(X, y, train, val, fold)
    device = torch.device(device)
    torch.manual_seed(int(seed))
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = not quick
        torch.backends.cudnn.deterministic = False
    model = SequenceModel(kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(int(seed) + 1000 * int(fold))
    batch, epochs = (64, 2) if quick else (512, 40)
    steps = ceil(len(train) / batch)
    if quick:
        steps = min(2, steps)
    weights = np.ones(len(train)) / len(train)
    validation = X[val]
    model.best_score, model.best_epoch = -np.inf, 0
    for epoch in range(1, epochs + 1):
        model.train()
        draws = rng.choice(len(train), size=(steps, batch), replace=True, p=weights)
        for positions in draws:
            rows = train[positions]
            x = torch.as_tensor(X[rows], dtype=torch.float32, device=device)
            targets = torch.as_tensor(y[rows], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits.float(), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        score = _score(y[val], predict_net(model, validation))
        if score > model.best_score + 1e-6:
            model.best_score, model.best_epoch = score, epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch >= 12 and epoch - model.best_epoch >= 8:
            break
    model.epochs_run = epoch
    model.load_state_dict(best)
    return model.eval()


class BoostingPrefix:
    def __init__(self, kind, estimator, rounds):
        self.kind = kind
        self.estimator = estimator
        self.rounds = rounds
        self.classes_ = estimator.classes_

    def predict_proba(self, X):
        if self.kind == "XGBoost":
            return self.estimator.predict_proba(X, iteration_range=(0, self.rounds))
        return self.estimator.predict_proba(X, ntree_end=self.rounds, thread_count=4)


def _tree_grid(kind, quick):
    if kind == "HGB":
        yield {"max_iter": 4 if quick else 200}
    elif kind in ("DT", "RF"):
        leaves = [10, 20, 40, 80] if kind == "DT" else [10, 20]
        features = [None] if kind == "DT" else ["sqrt", 0.8]
        if quick:
            leaves, features = leaves[:1], features[:1]
        for depth, leaf, fraction in product([4, 6], leaves, features):
            cfg = dict(max_depth=depth, min_samples_leaf=leaf, max_features=fraction)
            if kind == "RF":
                cfg["n_estimators"] = 8 if quick else 300
            yield cfg
    elif kind in ("XGBoost", "CatBoost"):
        for depth in [4, 6]:
            yield dict(max_depth=depth, fit_rounds=4 if quick else 600)
    else:
        raise ValueError(f"Unknown tree model: {kind}")


def _tree(kind, cfg, seed):
    threads = 2 if seed == 2026 else 4
    if kind == "HGB":
        return HistGradientBoostingClassifier(
            max_iter=cfg["max_iter"], learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=20, max_bins=255, l2_regularization=0.1,
            early_stopping=False, random_state=seed,
        )
    if kind in ("DT", "RF"):
        common = dict(
            criterion="gini", max_depth=cfg["max_depth"], min_samples_split=20,
            min_samples_leaf=cfg["min_samples_leaf"], max_features=cfg["max_features"],
            class_weight=None, random_state=seed,
        )
        if kind == "DT":
            return DecisionTreeClassifier(**common)
        return RandomForestClassifier(
            **common, n_estimators=cfg["n_estimators"], bootstrap=True, n_jobs=4
        )
    if kind == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            objective="multi:softprob", num_class=4, max_depth=cfg["max_depth"],
            learning_rate=0.05, n_estimators=cfg["fit_rounds"], subsample=0.8,
            colsample_bytree=0.8, reg_lambda=5, min_child_weight=5,
            tree_method="hist", n_jobs=threads, random_state=seed,
        )
    if kind == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            loss_function="MultiClass", depth=cfg["max_depth"], learning_rate=0.05,
            iterations=cfg["fit_rounds"], l2_leaf_reg=5, grow_policy="SymmetricTree",
            boosting_type="Plain", bootstrap_type="Bernoulli", subsample=0.8, rsm=0.8,
            random_seed=seed, thread_count=threads, allow_writing_files=False,
            verbose=False, use_best_model=False, task_type="CPU",
        )
    raise ValueError(f"Unknown tree model: {kind}")


def fit_tree(kind, X, y, train, val, seed, fold, quick, config=None):
    if X.ndim != 2 or X.shape[1] not in (53, 1643):
        raise ValueError("Expected a matrix with 53 or 1643 features")
    train, val, y = _split(X, y, train, val, fold)
    x_fit, y_fit = X[train], y[train]
    select = config is None and kind != "HGB"
    if select:
        x_val, y_val = X[val], y[val]
    grid = _tree_grid(kind, quick) if config is None else [dict(config)]
    prefixes = [2, 4] if quick else [100, 200, 400, 600]
    best_key, best_model, best_config = None, None, None
    with threadpool_limits(limits=4):
        for cfg in grid:
            estimator = _tree(kind, cfg, int(seed)).fit(x_fit, y_fit)
            if not np.array_equal(estimator.classes_, np.arange(4)):
                raise RuntimeError("Unexpected class order")
            boosted = kind in ("XGBoost", "CatBoost")
            if not select:
                if boosted:
                    estimator = BoostingPrefix(kind, estimator, cfg["rounds"])
                return estimator, cfg
            for rounds in prefixes if boosted else [0]:
                model = BoostingPrefix(kind, estimator, rounds) if boosted else estimator
                score = _score(y_val, model.predict_proba(x_val))
                key = (-score, cfg["max_depth"], rounds)
                if best_key is None or key < best_key:
                    best_key, best_model = key, model
                    best_config = {**cfg, "ties": 1}
                    if boosted:
                        best_config["rounds"] = rounds
                elif key == best_key:
                    best_config["ties"] += 1
    return best_model, best_config
