"""One evaluation for every method and domain.

For each scored split it reports:
  * the field's headline metric (accuracy, AUC, ICBHI score, cmAP) with a grouped 90% bootstrap interval;
  * a confusion matrix;
  * per-class precision, recall, F1 and support, plus macro and weighted averages.

Hard decisions need a threshold where the model outputs scores. Binary (MIMII) uses the threshold that
maximises F1 on the validation machine; multilabel (birds) uses one such threshold per species, also
from validation. The test split never chooses anything.
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             precision_recall_curve)

from . import config, metrics, prepare

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def class_names(domain):
    if domain == "esc50":
        idx = pd.read_csv(config.CLIPS / "esc50" / "index.csv")
        return idx.drop_duplicates("label").sort_values("label").label_name.tolist()
    if domain == "icbhi":
        return prepare.ICBHI_CLASSES
    if domain == "mimii":
        return ["normal", "abnormal"]
    return (config.CLIPS / "birds" / "classes.txt").read_text().split("\n")


def targets(domain, index):
    if config.DOMAINS[domain]["task"] == "multilabel":
        return prepare.multihot(index.labels, len(class_names(domain)))
    return index.label.to_numpy()


def best_f1_threshold(y, s):
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f1[:-1])])


def thresholds(domain, y_val, s_val):
    task = config.DOMAINS[domain]["task"]
    if task == "binary":
        return best_f1_threshold(y_val, s_val[:, 1])
    if task == "multilabel":
        return [best_f1_threshold(y_val[:, k], s_val[:, k]) for k in range(y_val.shape[1])]
    return None


def decide(domain, s, thr):
    task = config.DOMAINS[domain]["task"]
    if task == "binary":
        return (s[:, 1] >= thr).astype(int)
    if task == "multilabel":
        return (s >= np.asarray(thr)[None, :]).astype(int)
    return s.argmax(1)


def report(domain, y, s, groups, thr, names):
    pred = decide(domain, s, thr)
    task = config.DOMAINS[domain]["task"]
    out = {"n": int(len(y)), config.DOMAINS[domain]["metric"]: metrics.score(domain, y, s),
           "ci90": metrics.bootstrap(domain, y, s, groups),
           "ci_unit": "groups" if pd.Series(groups).nunique() > 1 else "clips within one group"}
    if task == "multilabel":
        out["confusion_per_class"] = {n: confusion_matrix(y[:, k], pred[:, k], labels=[0, 1]).tolist()
                                      for k, n in enumerate(names)}
        out["auroc_macro"] = metrics.macro_auroc(y, s)
        labels = list(range(len(names)))
    else:
        labels = list(range(len(names)))
        out["confusion"] = confusion_matrix(y, pred, labels=labels).tolist()
    out["per_class"] = classification_report(y, pred, labels=labels, target_names=names, output_dict=True,
                                             zero_division=0)
    if domain == "icbhi":
        out.update(metrics.icbhi_parts(y, s))
    if task == "binary":     # abnormal is the minority: the PR curve shows what ROC AUC can hide
        out["pr_auc"] = float(average_precision_score(y, s[:, 1]))
    return out


def slices(domain, index):
    """(name, row mask) pairs. MIMII has one model per machine; its test machine is also scored at -6 dB."""
    if domain != "mimii":
        return [("all", np.ones(len(index), bool))]
    return [(m, (index.machine == m).to_numpy()) for m in config.MIMII_MACHINES if (index.machine == m).any()]


def summarize(domain, method, index, scores):
    """scores: (N, C) for every row of index (train rows may be NaN). Writes results/<domain>_<method>.json."""
    y_all, names = targets(domain, index), class_names(domain)
    res = {"domain": domain, "method": method, "metric": config.DOMAINS[domain]["metric"], "slices": {}}
    for name, mask in slices(domain, index):
        val = mask & (index.split == "val").to_numpy()
        thr = thresholds(domain, y_all[val], scores[val])
        block = {"threshold": thr, "val": report(domain, y_all[val], scores[val], index.group[val], thr, names)}
        tests = index.snr.unique() if domain == "mimii" else [None]
        for snr in tests:
            t = mask & (index.split == "test").to_numpy()
            if snr is not None:
                t &= (index.snr == snr).to_numpy()
            key = "test" if snr in (None, "6_dB") else f"test_{snr}"
            if t.any():
                block[key] = report(domain, y_all[t], scores[t], index.group[t], thr, names)
        res["slices"][name] = block
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    (config.RESULTS / f"{domain}_{method}.json").write_text(json.dumps(res, indent=1))
    np.save(config.RESULTS / f"{domain}_{method}_scores.npy", scores.astype(np.float32), allow_pickle=False)
    plot(res, names)
    print(headline(res))
    return res


def headline(res):
    m = res["metric"]
    lines = []
    for name, b in res["slices"].items():
        for split in [k for k in b if k.startswith(("val", "test"))]:
            r = b[split]
            pc = r["per_class"]["macro avg"]
            lines.append(f"{res['domain']:>6} {res['method']:<10} {name:<6} {split:<10} {m} {r[m]:.3f} "
                         f"[{r['ci90'][0]:.3f}, {r['ci90'][1]:.3f}]  macro P {pc['precision']:.3f} "
                         f"R {pc['recall']:.3f} F1 {pc['f1-score']:.3f}  n={r['n']}")
    return "\n".join(lines)


def plot(res, names):
    """Test confusion matrix (row-normalised) per slice; for birds, per-species precision/recall/F1 bars."""
    d = config.REPORTS / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for name, b in res["slices"].items():
        r = b["test"]
        if "confusion" in r:
            cm = np.asarray(r["confusion"], float)
            cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            k = len(names)
            fig, ax = plt.subplots(figsize=(max(4, k * 0.28 + 2), max(3.5, k * 0.28 + 1.5)))
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(k), names, rotation=90 if k > 6 else 0, fontsize=7 if k > 6 else 9)
            ax.set_yticks(range(k), names, fontsize=7 if k > 6 else 9)
            if k <= 6:
                for i in range(k):
                    for j in range(k):
                        ax.text(j, i, f"{int(cm[i, j])}\n{cmn[i, j]:.0%}", ha="center", va="center",
                                color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"{res['domain']} {name} - {res['method']} (test)")
        else:
            pc = r["per_class"]
            vals = np.array([[pc[n]["precision"], pc[n]["recall"], pc[n]["f1-score"]] for n in names])
            fig, ax = plt.subplots(figsize=(9, 3.5))
            x = np.arange(len(names))
            for j, lab in enumerate(["precision", "recall", "F1"]):
                ax.bar(x + (j - 1) * 0.27, vals[:, j], 0.27, label=lab)
            ax.set_xticks(x, names, rotation=90, fontsize=8)
            ax.set_ylim(0, 1)
            ax.legend(fontsize=8)
            ax.set_title(f"{res['domain']} - {res['method']} (test, per-species thresholds from val)")
        fig.tight_layout()
        fig.savefig(d / f"{res['domain']}_{name}_{res['method']}.png", dpi=130)
        plt.close(fig)
