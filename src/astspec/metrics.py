"""Each domain is scored with the metric its own field reports, plus a grouped bootstrap interval.

The bootstrap resamples whole groups (source recording, patient, soundscape recording), because
clips from one source are not independent: resampling clips would make the intervals too narrow.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config


def accuracy(y, scores):
    return float((np.asarray(scores).argmax(1) == np.asarray(y)).mean())


def auc(y, scores):
    s = np.asarray(scores)
    return float(roc_auc_score(y, s[:, 1] if s.ndim == 2 else s))


def icbhi_score(y, scores):
    """ICBHI 2017: classes 0 normal, 1 crackle, 2 wheeze, 3 both.
    Specificity = normals called normal; sensitivity = abnormal cycles given exactly the right class."""
    y, p = np.asarray(y), np.asarray(scores).argmax(1)
    sp = (p[y == 0] == 0).mean()
    se = (p[y > 0] == y[y > 0]).mean()
    return float((sp + se) / 2)


def icbhi_parts(y, scores):
    y, p = np.asarray(y), np.asarray(scores).argmax(1)
    return {"specificity": float((p[y == 0] == 0).mean()), "sensitivity": float((p[y > 0] == y[y > 0]).mean())}


def cmap(y, scores):
    """Class-wise mean average precision over classes that occur in y (BirdSet's headline metric)."""
    y, s = np.asarray(y), np.asarray(scores)
    present = y.sum(0) > 0
    return float(np.mean([average_precision_score(y[:, k], s[:, k]) for k in np.flatnonzero(present)]))


METRICS = {"accuracy": accuracy, "auc": auc, "icbhi_score": icbhi_score, "cmap": cmap}


def score(domain, y, scores):
    return METRICS[config.DOMAINS[domain]["metric"]](y, scores)


def bootstrap(domain, y, scores, groups, n=1000, seed=config.SEED):
    """90% interval, resampling groups with replacement. With a single group (MIMII: one machine per split)
    there is nothing to resample between, so clips are resampled instead: that interval is noise within the
    one machine, not the spread across machines (see ci_unit)."""
    y, s, g = np.asarray(y), np.asarray(scores), np.asarray(groups).astype(str)     # a few recordists are blank
    if len(np.unique(g)) < 2:
        g = np.arange(len(y)).astype(str)
    ids, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        try:
            out.append(score(domain, y[idx], s[idx]))
        except ValueError:          # a resample with one class only (AUC undefined); skip it
            continue
    return [float(np.quantile(out, 0.05)), float(np.quantile(out, 0.95))]


def macro_auroc(y, scores):
    y, s = np.asarray(y), np.asarray(scores)
    ok = (y.sum(0) > 0) & (y.sum(0) < len(y))
    return float(np.mean([roc_auc_score(y[:, k], s[:, k]) for k in np.flatnonzero(ok)]))
