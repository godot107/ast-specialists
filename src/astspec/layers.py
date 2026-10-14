"""Which depth of the frozen AST knows each domain? A linear probe on each of the 13 layer embeddings
(patch embeddings + 12 transformer blocks, mean over tokens). The layer is chosen on validation; test is
scored once, for that layer only.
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

C_GRID = [0.01, 0.1, 1.0]


def run(domain):
    _, index = prepare.load(domain)
    L = features.cached(domain, "astlayers").astype(np.float32)          # (N, 13, 768)
    y = evaluate.targets(domain, index)
    task = config.DOMAINS[domain]["task"]
    k = y.shape[1] if task == "multilabel" else len(evaluate.class_names(domain))
    out = {"domain": domain, "metric": config.DOMAINS[domain]["metric"], "slices": {}}
    for name, mask in evaluate.slices(domain, index):
        tr = mask & (index.split == "train").to_numpy()
        va = mask & (index.split == "val").to_numpy()
        per_layer = []
        for layer in range(L.shape[1]):
            X = L[:, layer]
            best = (-np.inf, None, None)
            for C in C_GRID:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    m = probe._model(task, C).fit(X[tr], y[tr])
                v = metrics.score(domain, y[va], probe._scores(m, X[va], task, k))
                if v > best[0]:
                    best = (v, C, m)
            per_layer.append({"layer": layer, "val": best[0], "C": best[1]})
            print(f"{domain} {name} layer {layer:>2}  val {out['metric']} {best[0]:.3f}", flush=True)
        top = max(per_layer, key=lambda r: r["val"])
        out["slices"][name] = {"per_layer": per_layer, "chosen_layer": top["layer"]}
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    (config.RESULTS / f"{domain}_layers.json").write_text(json.dumps(out, indent=1))
    plot(out)
    return out


def best_layer_scores(domain):
    """Probe scores from the val-chosen layer, for every row, to run through evaluate.summarize."""
    _, index = prepare.load(domain)
    res = json.loads((config.RESULTS / f"{domain}_layers.json").read_text())
    L = features.cached(domain, "astlayers").astype(np.float32)
    y = evaluate.targets(domain, index)
    task = config.DOMAINS[domain]["task"]
    k = y.shape[1] if task == "multilabel" else len(evaluate.class_names(domain))
    scores = np.full((len(index), k), np.nan)
    for name, mask in evaluate.slices(domain, index):
        s = res["slices"][name]
        layer = s["chosen_layer"]
        C = s["per_layer"][layer]["C"]
        tr = mask & (index.split == "train").to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = probe._model(task, C).fit(L[tr, layer], y[tr])
        scores[mask] = probe._scores(m, L[mask, layer], task, k)
    return evaluate.summarize(domain, "ast_layer_probe", index, scores)


def plot(out):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for name, s in out["slices"].items():
        ax.plot([r["layer"] for r in s["per_layer"]], [r["val"] for r in s["per_layer"]], marker="o",
                label=name if name != "all" else out["domain"])
    ax.set_xlabel("AST layer (0 = patch embeddings)")
    ax.set_ylabel(f"val {out['metric']}")
    ax.set_title(f"{out['domain']}: what each layer knows (frozen)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.REPORTS / "figures" / f"{out['domain']}_layers.png", dpi=130)
    plt.close(fig)
