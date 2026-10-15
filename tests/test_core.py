import numpy as np
import pandas as pd
import pytest
import torch
from transformers import ASTConfig

from astspec import config, evaluate, metrics, models, prepare


def test_fit_pads_cuts_and_repeats():
    x = np.arange(5, dtype=np.float32)
    assert list(prepare.fit(x, 3)) == [0, 1, 2]
    assert list(prepare.fit(x, 7)) == [0, 1, 2, 3, 4, 0, 0]
    assert list(prepare.fit(x, 7, mode="repeat")) == [0, 1, 2, 3, 4, 0, 1]


@pytest.mark.parametrize("clip_s", [5.0, 8.0, 10.0])
def test_frame_count_matches_fbank(clip_s):
    x = np.random.default_rng(0).normal(0, 0.1, (1, int(clip_s * config.SR))).astype(np.float32)
    assert models.fbank(x, clip_s).shape == (1, models.n_frames(clip_s), 128)


def test_position_embedding_crop_keeps_leading_time_columns():
    src = ASTConfig(max_length=1024)
    dst = ASTConfig(max_length=498)
    f, t = 12, 101
    grid = torch.arange(f * t, dtype=torch.float32).reshape(1, f * t, 1).expand(1, f * t, 4)
    pe = torch.cat([torch.full((1, 2, 4), -1.0), grid], 1)
    out = models.crop_position_embeddings(pe, src, dst)
    t2 = (498 - 16) // 10 + 1
    assert out.shape == (1, 2 + f * t2, 4)
    assert torch.equal(out[0, :2], pe[0, :2])
    kept = out[0, 2:, 0].reshape(f, t2)
    assert torch.equal(kept, torch.arange(f * t).float().reshape(f, t)[:, :t2])


def test_icbhi_score_definition():
    y = np.array([0, 0, 1, 2, 3])
    pred = np.array([0, 1, 1, 3, 3])                # sp 1/2, se 2/3 (wheeze called both is wrong)
    s = np.eye(4)[pred]
    assert metrics.icbhi_score(y, s) == pytest.approx((0.5 + 2 / 3) / 2)


def test_cmap_ignores_absent_classes():
    y = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]])
    s = np.array([[0.9, 0.1, 0.5], [0.2, 0.8, 0.5], [0.7, 0.3, 0.5]])
    assert metrics.cmap(y, s) == pytest.approx(1.0)


def test_threshold_comes_from_validation_scores():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    thr = evaluate.best_f1_threshold(y, s)
    assert thr == pytest.approx(0.35)                # recall 1, precision 2/3 beats thr 0.8 (F1 0.67)


def test_bootstrap_resamples_groups():
    y = np.array([0, 1] * 20)
    s = np.eye(2)[y]
    lo, hi = metrics.bootstrap("esc50", y, s, groups=np.repeat(np.arange(8), 5))
    assert lo == hi == 1.0


def test_bootstrap_single_group_resamples_clips():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.c_[1 - y, y] * 0.6 + rng.random((200, 2)) * 0.4      # imperfect scores: AUC varies by resample
    lo, hi = metrics.bootstrap("mimii", y, s, groups=np.zeros(200))
    assert lo < hi


def test_multihot():
    y = prepare.multihot(pd.Series(["0;2", "", np.nan, "1"]), 3)
    assert y.tolist() == [[1, 0, 1], [0, 0, 0], [0, 0, 0], [0, 1, 0]]


@pytest.mark.parametrize("domain", ["esc50", "icbhi", "birds", "mimii"])
def test_prepared_splits_share_no_group(domain):
    path = config.CLIPS / domain / "index.csv"
    if not path.exists():
        pytest.skip(f"{domain} not prepared")
    idx = pd.read_csv(path)
    groups = {s: set(idx.loc[idx.split == s, "group"].astype(str)) for s in ("train", "val", "test")}
    if domain == "birds":                        # test is a different recording setup; train/val by recordist
        assert not groups["train"] & groups["val"]
        return
    if domain == "esc50":
        # Known quirk of the official folds: 4 of 1,524 Freesound sources were cut into two different
        # classes (hen/rooster, clock_alarm/clock_tick) placed in neighbouring folds. Same source, never
        # same label; kept so results stay comparable with the literature.
        shared = (groups["train"] & groups["val"]) | (groups["train"] & groups["test"]) | (groups["val"] & groups["test"])
        assert len(shared) <= 2
        for g in shared:
            labels = idx.loc[idx.group.astype(str) == g].groupby("split").label.apply(set)
            assert not set.intersection(*labels), g
        return
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]


def test_safetensors_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS", tmp_path)
    m = models.build(5.0, 3)
    models.save(m, "t", {"clip_s": 5.0, "num_labels": 3})
    m2, _ = models.load("t")
    for (k, a), (_, b) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), k
    assert not list(tmp_path.rglob("*.bin")) and not list(tmp_path.rglob("*.pt"))


def test_curve_samples_whole_groups_from_train_only():
    from astspec import curve
    idx = pd.DataFrame({"split": ["train"] * 8 + ["val"] * 2,
                        "group": ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"],
                        "label": [0, 0, 0, 0, 1, 1, 1, 1, 0, 1]})
    y = idx.label.to_numpy()
    rows = curve.sample(idx, y, np.ones(len(idx), bool), 1, "multiclass", np.random.default_rng(0))
    assert set(idx.split[rows]) == {"train"}
    assert len(rows) == 4 and idx.group[rows].nunique() == 2           # one whole group per class


def test_anomaly_score_grows_away_from_normal_cloud():
    from astspec import anomaly
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, (500, 5))
    probe_pts = np.array([[0, 0, 0, 0, 0], [6, 6, 6, 6, 6]], float)
    s = anomaly.mahalanobis_scores(normal, probe_pts)
    assert s[1] > 10 * s[0]
