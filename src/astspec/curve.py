"""Label-efficiency curve: how many labelled examples per class does each method need?

For k labelled training examples per class (sampled by source group, so k means k independent recordings,
patients or machines' clips rather than k windows of one recording), fit the probe on that subset, choose C
on the full validation split, and score the test split. Repeated over seeds; reports mean and the 10th-90th
percentile across seeds. 'all' is the full training split.
"""
from __future__ import annotations

import json
import warnings

import matplotlib
import numpy as np
from sklearn.exceptions import ConvergenceWarning

from . import config, evaluate, features, metrics, prepare, probe

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KS = [1, 2, 5, 10, 25, 50, 100, "all"]
SEEDS = 5


def _primary(y, task):
    return y.argmax(1) if task == "multilabel" else y


def sample(index, y, mask, k, task, rng):
    """Up to k training groups per class; all of each chosen group's training rows."""
    tr = np.flatnonzero(mask & (index.split == "train").to_numpy())
    if k == "all":
        return tr
    cls = _primary(y[tr], task)
    groups = index.group.astype(str).to_numpy()[tr]
    keep = []
    for c in np.unique(cls):
        g = np.unique(groups[cls == c])
        chosen = set(rng.choice(g, min(k, len(g)), replace=False))
        keep.append(tr[(cls == c) & np.isin(groups, list(chosen))])
    return np.concatenate(keep)


def fit_eval(domain, X, y, index, mask, rows, task, k_out):
    va = np.flatnonzero(mask & (index.split == "val").to_numpy())
    te = np.flatnonzero(mask & (index.split == "test").to_numpy()
                        & ((index.snr == "6_dB").to_numpy() if domain == "mimii" else True))
    best = (-np.inf, None)
    for C in probe.C_GRID:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = probe._model(task, C).fit(X[rows], y[rows])
        v = metrics.score(domain, y[va], probe._scores(m, X[va], task, k_out))
        if v > best[0]:
            best = (v, m)
    return metrics.score(domain, y[te], probe._scores(best[1], X[te], task, k_out))


def run(domain, kinds=("mfcc", "ast")):
    _, index = prepare.load(domain)
    y = evaluate.targets(domain, index)
    task = config.DOMAINS[domain]["task"]
    k_out = y.shape[1] if task == "multilabel" else len(evaluate.class_names(domain))
    out = {"domain": domain, "metric": config.DOMAINS[domain]["metric"], "ks": [str(k) for k in KS], "curves": {}}
    for kind in kinds:
        X = features.cached(domain, kind)
        for name, mask in evaluate.slices(domain, index):
            key = f"{kind}" + ("" if name == "all" else f"/{name}")
            rows = []
            tr = mask & (index.split == "train").to_numpy()
            prim = _primary(y[tr], task)
            most = max(index.group.astype(str)[tr][prim == c].nunique() for c in np.unique(prim))
            for k in [k for k in KS if k == "all" or k < most]:      # beyond `most`, k is the full split
                vals = []
                for seed in range(1 if k == "all" else SEEDS):
                    rng = np.random.default_rng(config.SEED + seed)
                    sel = sample(index, y, mask, k, task, rng)
                    vals.append(fit_eval(domain, X, y, index, mask, sel, task, k_out))
                rows.append({"k": str(k), "mean": float(np.mean(vals)), "p10": float(np.quantile(vals, 0.1)),
                             "p90": float(np.quantile(vals, 0.9)), "n_train": int(len(sel))})
                print(f"{domain} {key:<10} k={str(k):>4}  {out['metric']} {rows[-1]['mean']:.3f}  "
                      f"[{rows[-1]['p10']:.3f}, {rows[-1]['p90']:.3f}]  n_train={len(sel)}", flush=True)
            out["curves"][key] = rows
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    (config.RESULTS / f"{domain}_curve.json").write_text(json.dumps(out, indent=1))
    plot(out)
    return out


def plot(out):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    x = np.arange(len(out["ks"]))
    for key, rows in out["curves"].items():
        xs = [out["ks"].index(r["k"]) for r in rows]                 # skipped ks leave gaps
        ax.plot(xs, [r["mean"] for r in rows], marker="o", label=key)
        ax.fill_between(xs, [r["p10"] for r in rows], [r["p90"] for r in rows], alpha=0.2)
    ax.set_xticks(x, out["ks"])
    ax.set_xlabel("labelled training groups per class")
    ax.set_ylabel(f"test {out['metric']}")
    ax.set_title(f"{out['domain']}: label efficiency")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    d = config.REPORTS / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{out['domain']}_curve.png", dpi=130)
    plt.close(fig)
