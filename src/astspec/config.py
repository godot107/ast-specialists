"""Single source of truth: paths, audio front end, the base model, and the four domains.

Every domain is resampled to 16 kHz mono and cut to a fixed clip length, then fed to the same
AST front end (128 mel bins, 10 ms hop), so the only thing that changes between domains is the
data and the label head.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"          # downloaded archives and their extracted contents
CLIPS = DATA / "clips"      # per-domain 16 kHz mono float16 arrays + index.csv
EMB = DATA / "embeddings"   # frozen-AST embeddings for the linear probe
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
RESULTS = REPORTS / "results"

SEED = 42
SR = 16_000

# AST checkpoint pre-trained on AudioSet (ImageNet init, 10 s input, 10x10 patch stride).
# Its feature extractor fixes the front end: 128 mel bins, 25 ms window, 10 ms hop, AudioSet norm.
BASE_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"

# Each domain: what is classified, how the honest split is drawn, and the metric that field reports.
DOMAINS = {
    "esc50": {
        "title": "Environmental sounds (ESC-50)",
        "task": "multiclass",            # 50 classes, 40 clips each
        "clip_s": 5.0,
        "split": "official folds: train 1-3, val 4, test 5 (clips cut from one recording share a fold)",
        "metric": "accuracy",
        "license": "CC BY-NC 3.0",
        "role": "control: AudioSet already covers these sounds, so specialising should buy little",
    },
    "mimii": {
        "title": "Machine faults (MIMII pumps and valves)",
        "task": "binary",                # abnormal vs normal, one model per machine type
        "clip_s": 10.0,
        "split": "by machine ID: train id_00 + id_02, val id_04, test id_06 (a machine never heard in training)",
        "metric": "auc",
        "license": "CC BY-SA 4.0",
        "role": "industrial: factory noise, faults AudioSet never labels",
    },
    "icbhi": {
        "title": "Lung sounds (ICBHI 2017)",
        "task": "multiclass",            # respiratory cycle: normal / crackle / wheeze / both
        "clip_s": 8.0,
        "split": "patient-disjoint: no patient appears in two splits",
        "metric": "icbhi_score",         # mean of specificity and sensitivity, the field's standard
        "license": "ICBHI 2017 database terms (research use)",
        "role": "clinical: stethoscope audio, small and imbalanced",
    },
    "birds": {
        "title": "Bird species (BirdSet HSN)",
        "task": "multilabel",            # 21 species, several can call in one 5 s window
        "clip_s": 5.0,
        "split": "train on Xeno-canto focal recordings, test on field soundscapes from the High Sierra Nevada",
        "metric": "cmap",                # class-wise mean average precision
        "license": "CC BY-NC-SA (Xeno-canto recordings; see BirdSet card)",
        "role": "ecology: train/test domain shift from curated calls to noisy field audio",
    },
}

# Download sources. MIMII files come from the Zenodo record (sizes checked against its API).
ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
MIMII_RECORD = "https://zenodo.org/api/records/3384388"
MIMII_MACHINES = ["pump", "valve"]            # continuous vs impulsive; fan and slider are optional extras (Zenodo serves ~0.3 MB/s per connection)
MIMII_SNRS = ["6_dB", "-6_dB"]                 # train at 6 dB; -6 dB on the test machine is the noise check
MIMII_IDS = {"train": ["id_00", "id_02"], "val": ["id_04"], "test": ["id_06"]}
ICBHI_KAGGLE = "vbookshelf/respiratory-sound-database"
BIRDSET_BASE = "https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/data/HSN"
BIRDSET_FILES = (["HSN_metadata_train.parquet", "HSN_metadata_test_5s.parquet", "HSN_test5s_shard_0001.tar.gz"]
                 + [f"HSN_train_shard_{i:04d}.tar.gz" for i in range(1, 8)])
