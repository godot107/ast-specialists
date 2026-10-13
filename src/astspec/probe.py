"""Logistic regression on fixed features: 'mfcc' (classic baseline) or 'ast' (frozen AudioSet AST, the
general model as-is). The inverse regularisation C is chosen on validation by the domain's metric.
MIMII fits one model per machine type, matching the fine-tuned setup.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, evaluate, features, metrics, prepare

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]


def _model(task, C):
    lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    return make_pipeline(StandardScaler(), OneVsRestClassifier(lr) if task == "multilabel" else lr)


def _scores(model, X, task, k):
    p = model.predict_proba(X)
    if task != "multilabel" and p.shape[1] < k:          # a class missing from training: keep columns aligned
        full = np.zeros((len(X), k))
        full[:, model[-1].classes_] = p
        return full
    return p


def fit_slice(domain, X, y, index, mask):
    task = config.DOMAINS[domain]["task"]
    k = y.shape[1] if task == "multilabel" else len(evaluate.class_names(domain))
    tr = mask & (index.split == "train").to_numpy()
    va = mask & (index.split == "val").to_numpy()
    best = (-np.inf, None, None)
    for C in C_GRID:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = _model(task, C).fit(X[tr], y[tr])
        v = metrics.score(domain, y[va], _scores(m, X[va], task, k))
        print(f"    C={C:<6} val {config.DOMAINS[domain]['metric']} {v:.3f}")
        if v > best[0]:
            best = (v, C, m)
    print(f"    chose C={best[1]}")
    return best[2], best[1], k


def run(domain, kind):
    _, index = prepare.load(domain)
    X = features.cached(domain, kind)
    y = evaluate.targets(domain, index)
    task = config.DOMAINS[domain]["task"]
    scores = np.full((len(index), y.shape[1] if task == "multilabel" else len(evaluate.class_names(domain))), np.nan)
    for name, mask in evaluate.slices(domain, index):
        print(f"{domain} {kind} {name}")
        m, C, k = fit_slice(domain, X, y, index, mask)
        scores[mask] = _scores(m, X[mask], task, k)
    return evaluate.summarize(domain, "mfcc_lr" if kind == "mfcc" else "ast_probe", index, scores)
