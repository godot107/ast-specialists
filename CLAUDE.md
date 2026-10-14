# ast-specialists

Trello #64 (Audio Classification using Transformers) and #63 (Fine Tuning Transformer).
**Question: how much does fine-tuning one general audio model (the AudioSet AST) buy in four specialised
domains, compared with using it frozen and with a classic MFCC baseline?** The answer is expected to differ
by domain, and that difference is the point.

## Domains (`config.DOMAINS`)

| Domain | Data | Task | Honest split | Metric |
|---|---|---|---|---|
| `esc50` | ESC-50 | 50 classes | official folds (train 1-3, val 4, test 5) | accuracy |
| `mimii` | MIMII pump + valve | normal vs abnormal, one model per machine | by machine ID (train 00/02, val 04, test 06); test also at -6 dB | ROC AUC, PR AUC |
| `icbhi` | ICBHI 2017 lung cycles | normal/crackle/wheeze/both | by patient (60/20/20) | ICBHI score (mean of Se, Sp) |
| `birds` | BirdSet HSN | 21 species, multilabel | train on Xeno-canto focal calls (val by recordist), test on field soundscapes | cmAP |

ESC-50 is the control: AudioSet already labels those sounds, so the frozen model should be close to
fine-tuned. The other three are sounds AudioSet never labels (machine faults, lung pathologies, specific species
in the field).

## Methods

1. `baseline` / `probe mfcc`: 80 MFCC statistics + logistic regression.
2. `probe`: frozen AudioSet AST pooled embedding (768) + logistic regression (the general model as-is).
3. `layers`: the same probe on each of the 13 layer embeddings; layer chosen on val.
4. `curve`: label efficiency, k labelled *groups* per class (k = 1, 2, 5, 10, ...), 5 draws, C chosen on full val.
5. `anomaly` (MIMII only): normal-only training, Mahalanobis (Ledoit-Wolf) distance; DCASE 2020 Task 2 setting.
6. `finetune`: full AST fine-tune, new head, SpecAugment, early stopping on val metric (GPU).
   Planned: partial fine-tune (last blocks / LoRA) and linear-probe-then-fine-tune.

All are scored by `evaluate.summarize` with the field's metric (grouped bootstrap 90% CI), a confusion
matrix, and per-class precision / recall / F1 (macro and weighted). Binary and multilabel thresholds are chosen on
val (max F1), never on test.

## Run

```bash
source .venv/bin/activate        # own venv: torch 2.14 cu130, transformers 5.19
pytest -q
python -m astspec fetch          # MIMII from Zenodo is slow (~0.7 MB/s per file); downloads resume
python -m astspec prepare
python -m astspec cpu            # mfcc, probe, layers, curve (+ anomaly for mimii); embeddings ~0.6 s/clip on CPU
python -m astspec finetune esc50 # needs the GPU (CPU ~50 min/epoch on ESC-50)
python -m astspec table
```

## Key decisions

- **No pickle:** weights are a safetensors state_dict + `config.json`; loading rebuilds the model and is strict.
  Arrays are `.npy` loaded with `allow_pickle=False`.
- **Clip-length position embeddings:** the checkpoint expects 1024 frames; shorter domains cut the time axis of
  the position embeddings (AST paper) instead of padding, which roughly halves compute for 5 s clips.
- **Splits are made once, in `prepare`, from a group column.** `tests/` checks no group crosses splits.
  ESC-50 exception: 4 of 1,524 Freesound sources were cut into two different classes in neighbouring folds
  (hen/rooster, clock_alarm/clock_tick). Same source, never the same label; kept for comparability.
- **ICBHI split is ours:** the Kaggle mirror lacks the official 60/40 list, so scores are not digit-comparable to
  papers. Cycles are repeat-padded to 8 s.
- **MIMII scope:** pump and valve only (continuous vs impulsive). Zenodo serves ~0.3-0.7 MB/s per connection; the
  full 100 GB would take ~2 days. Wav members are read straight from the zips, channel 0.
- **Birds:** up to 3 windows per training recording, centred on BirdSet's detected events. 55% of test windows have
  no bird; they still count (false positives there are real false alarms).
- **Background jobs:** launch long downloads with the tool's background mode, not `nohup ... &` (the sandbox
  cut network access for detached children).
- **One CPU job at a time:** logistic-regression sweeps and the AST embedding pass both use every core; run in
  parallel they slowed each other several-fold. `python -m astspec cpu` runs the steps in order.
- **Docs:** README results and `blog.md` are filled from `reports/results/*.json`; references are verified
  (arXiv IDs checked 2026-10-13). Blog images use absolute raw.githubusercontent.com URLs (branch `master`).
