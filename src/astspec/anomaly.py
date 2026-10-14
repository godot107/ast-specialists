"""MIMII as plants actually face it: no fault recordings to train on.

Fit on the *normal* clips of the training machines only (id_00, id_02), score every clip by how far it sits
from that normal cloud, and check whether faulty clips of the unseen machines score higher. This is the
setting of DCASE 2020 Task 2 (Koizumi et al., 2020), so AUC and pAUC (false-positive rate <= 0.1) are reported
as there, plus the usual confusion matrix and P/R/F1 at a threshold chosen on the validation machine.

Score: Mahalanobis distance with a shrunk (Ledoit-Wolf) covariance, on standardised features.
Features: MFCC statistics, the frozen AST pooled embedding, and the AST layer that does best on validation.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from . import config, evaluate, features, prepare


def mahalanobis_scores(X_fit, X):
    mu, sd = X_fit.mean(0), X_fit.std(0) + 1e-6
    lw = LedoitWolf().fit((X_fit - mu) / sd)
    Z = (X - mu) / sd - lw.location_
    return np.einsum("ij,jk,ik->i", Z, lw.precision_, Z)


def pauc(y, s, max_fpr=0.1):
    """sklearn's standardised partial AUC (McClish); DCASE uses the raw pAUC, so compare trends, not digits."""
    return float(roc_auc_score(y, s, max_fpr=max_fpr))


def run(kinds=("mfcc", "ast", "astlayers")):
    domain = "mimii"
    _, index = prepare.load(domain)
    y = index.label.to_numpy()
    summary = {}
    for kind in kinds:
        X_all = features.cached(domain, kind).astype(np.float32)
        layers = range(X_all.shape[1]) if kind == "astlayers" else [None]
        scores = np.full((len(index), 2), np.nan)
        chosen = {}
        for machine, mask in evaluate.slices(domain, index):
            fit = mask & (index.split == "train").to_numpy() & (y == 0)       # normals only, labels never used
            va = mask & (index.split == "val").to_numpy()
            best = (-np.inf, None, None)
            for layer in layers:
                X = X_all if layer is None else X_all[:, layer]
                s = mahalanobis_scores(X[fit], X[mask])
                full = np.full(len(index), np.nan)
                full[mask] = s
                v = roc_auc_score(y[va], full[va])
                if v > best[0]:
                    best = (v, layer, full)
            chosen[machine] = best[1]
            scores[mask, 1] = best[2][mask]
            scores[mask, 0] = -best[2][mask]
        name = {"mfcc": "mfcc_anomaly", "ast": "ast_anomaly", "astlayers": "ast_layer_anomaly"}[kind]
        res = evaluate.summarize(domain, name, index, scores)
        for machine, mask in evaluate.slices(domain, index):
            for snr in index.snr.unique():
                t = mask & (index.split == "test").to_numpy() & (index.snr == snr).to_numpy()
                if t.any():
                    key = "test" if snr == "6_dB" else f"test_{snr}"
                    res["slices"][machine][key]["pauc_0.1"] = pauc(y[t], scores[t, 1])
            res["slices"][machine]["chosen_layer"] = chosen[machine]
        (config.RESULTS / f"{domain}_{name}.json").write_text(json.dumps(res, indent=1))
        summary[name] = res
    return summary
