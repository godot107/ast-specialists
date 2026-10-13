# One audio transformer, four specialists

**Where does fine-tuning a general audio model actually pay off?**

The Audio Spectrogram Transformer (AST) was trained on AudioSet: 2 million YouTube clips, 527 everyday sound
labels. This project takes that one model and specialises it for four jobs that a business might actually
have, then measures, with the same evaluation everywhere, how much specialisation buys over using the model as-is.

| Domain | The job | Why it is hard | Data |
|---|---|---|---|
| Environmental sounds | Tell a siren from a dog from rain | It isn't: AudioSet already covers these. **This is the control.** | ESC-50 |
| Machine faults | Flag a failing pump or valve from its sound | Factory noise; faults AudioSet never labels; a machine the model has never heard | MIMII |
| Lung sounds | Detect crackles and wheezes in a stethoscope recording | Small, imbalanced, varied devices; new patients only | ICBHI 2017 |
| Bird species | Identify 21 species in field recordings | Trained on clean close-up calls, tested on noisy all-day soundscapes | BirdSet (HSN) |

## Three ways to use the model, compared on every domain

1. **MFCC + logistic regression:** the classic baseline. 80 summary numbers per clip, no deep learning.
2. **Frozen AST + linear probe:** run the general model unchanged, train only a small classifier on its
   768-number summary of each clip. Cheap; shows what the general model already knows.
3. **Fine-tuned AST:** retrain the whole model on the domain. Expensive; the "specialist".

The gap between 2 and 3 is the value of specialisation. The expectation: small on ESC-50, larger where the sounds
are far from YouTube.

## Evaluation

Each domain uses the metric its own field reports, plus the same diagnostic set everywhere:

- **Headline metric** with a 90% bootstrap interval that resamples whole recordings, patients or machines (clips
  from one source are not independent): accuracy (ESC-50), ROC AUC and PR AUC (MIMII), ICBHI score = mean of
  sensitivity and specificity (lungs), class-wise mean average precision (birds).
- **Confusion matrix** (`reports/figures/`).
- **Per-class precision, recall and F1**, with macro and weighted averages (`reports/results/*.json`).
- **Thresholds** for yes/no decisions (machine faults, each bird species) are chosen on the validation split by
  best F1 and applied unchanged to test.

Splits are drawn once, by group, so nothing the model is tested on shares a source with training:
held-out ESC-50 fold, an unseen MIMII machine (also at -6 dB noise), unseen patients, and a different recording
setup for birds. Tests check that no group crosses splits.

## Results so far

Test split. Macro F1 uses thresholds chosen on validation.

| Domain | Method | Headline (90% CI) | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| ESC-50 | MFCC + LR | accuracy 0.440 (0.395-0.489) | 0.426 | 0.440 | 0.418 |
| Lungs | MFCC + LR | ICBHI score 0.400 (0.336-0.474) | 0.317 | 0.314 | 0.301 |
| Birds | MFCC + LR | cmAP 0.042 (0.038-0.062); val 0.308 | 0.070 | 0.084 | 0.020 |
| all | Frozen AST probe | running (CPU embeddings) | | | |
| all | Fine-tuned AST | waiting for the GPU | | | |
| Machines | all three | waiting for the MIMII download | | | |

Already visible: the bird baseline scores 0.31 cmAP on held-out *recordists* of clean calls and 0.04 on field
soundscapes. That collapse under a change of recording setup is the dataset-shift problem the birds domain was
chosen to expose.

![ICBHI confusion matrix, MFCC baseline](reports/figures/icbhi_all_mfcc_lr.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
python -m astspec fetch            # ~25 GB without MIMII; MIMII pump+valve ~30 GB more, slow from Zenodo
python -m astspec prepare
python -m astspec baseline
python -m astspec probe
python -m astspec finetune         # GPU
python -m astspec table
```

Weights are saved as safetensors with a JSON config and loaded strictly; nothing is pickled.

## Project layout

```
src/astspec/
  config.py     domains, splits, metrics, sources (single source of truth)
  fetch.py      resumable downloads (standard library only)
  prepare.py    16 kHz clips + index with the group split
  models.py     AST builder (position embeddings cut to clip length), safetensors save/load
  features.py   MFCC statistics, frozen-AST embeddings (cached)
  probe.py      logistic regression on fixed features, C chosen on val
  finetune.py   full fine-tune, SpecAugment, early stopping on val metric
  metrics.py    field metrics, grouped bootstrap
  evaluate.py   confusion matrices, per-class P/R/F1, thresholds from val, figures
tests/          splits, metric definitions, crop, threshold, round trip
```

## Data and licences

Code: MIT. Data is downloaded at run time and never committed:
ESC-50 (CC BY-NC 3.0), MIMII (CC BY-SA 4.0), ICBHI 2017 (research use, via the Kaggle mirror),
BirdSet HSN (Xeno-canto recordings CC BY-NC-SA; soundscapes CC BY 4.0).
Model: `MIT/ast-finetuned-audioset-10-10-0.4593` (BSD-3-Clause).

See `PRIOR_ART.md` for published reference numbers and the textbook review of the evaluation design.
