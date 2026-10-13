# Prior art and textbook review

## Published reference points

| Domain | Reference | Reported | Notes for comparison |
|---|---|---|---|
| ESC-50 | Gong, Chung, Glass, *AST: Audio Spectrogram Transformer* (Interspeech 2021) | 95.6% ± 0.4 accuracy, AudioSet + ImageNet pretraining | 5-fold CV mean; we report one fold (test = fold 5), so expect a wider interval |
| ICBHI | Bae et al., *Patch-Mix Contrastive Learning with AST on Respiratory Sound Classification* (Interspeech 2023) | ICBHI score ~59.6 (AST fine-tune), ~62.4 (Patch-Mix CL) | Official 60/40 split; ours is patient-disjoint 60/20/20, so comparable in kind only |
| Birds | Rauch et al., *BirdSet* (ICLR 2025) | cmAP per test site, including HSN | Same train (Xeno-canto) / test (soundscape) protocol; check the paper table before quoting a number |
| MIMII | Purohit et al., *MIMII Dataset* (DCASE 2019 workshop); DCASE 2020 Task 2 | autoencoder anomaly-detection AUC per machine ID | Those are unsupervised (normal-only training). Ours is supervised fault classification on an unseen machine, a different and easier-to-label question; say so when comparing |

The AST checkpoint used here, `MIT/ast-finetuned-audioset-10-10-0.4593`, is the authors' AudioSet model
(mAP 0.459).

## What we adopt

- AST paper: cut the position embeddings for shorter inputs; lower learning rate for the body than for the head;
  SpecAugment masking.
- ICBHI literature: one sample per respiratory cycle, repeat-padded to 8 s; report sensitivity, specificity and their
  mean, not accuracy.
- BirdSet: event-centred training windows; cmAP as the headline; the focal-to-soundscape shift as the real test.

## Our angle

One pipeline and one evaluation across four domains, with the frozen model as the explicit control. The question
is not "what is the best score on X" but "**where does specialisation pay, and by how much?**"

## Textbook review (textbook-kb, 2026-10-13; page numbers are PDF pages)

| Check | Source | Status |
|---|---|---|
| Accuracy alone misleads with imbalanced classes; report sensitivity and specificity from the confusion matrix | Han, Kamber, Pei, *Data Mining* 3e, p.405 | Done: confusion matrix + per-class P/R/F1 for every domain; ICBHI Se/Sp |
| Precision/recall trade-off depends on the threshold; pick it deliberately | Géron, *Hands-On ML* 2e, pp.121-122 | Thresholds chosen on val by max F1, applied unchanged to test |
| When one class matters most and is rare, use the precision-recall curve | Jansen, *ML for Algorithmic Trading* 2e, p.188 | **Added** PR AUC for MIMII abnormal (minority class) |
| Per-class report; macro vs weighted averages | Guido, Müller, *Intro to ML with Python*, p.315 | Both averages kept; macro is headline because classes are imbalanced |
| Preprocessing must be fit inside the training data only | Guido, Müller, p.325 | StandardScaler sits in the pipeline fit on train; C chosen on val |
| Random splits leak when samples share a source | Ameisen, *Building ML Powered Applications*, p.123 | Group splits by recording / machine / patient / recordist; tested. Found and documented the ESC-50 fold quirk |
| Feature-based transfer vs fine-tuning are two forms of transfer learning | Huyen, *AI Engineering*, p.598; Tunstall et al., *NLP with Transformers*, p.31 | That is exactly the probe vs fine-tune comparison |
| Train and deployment distributions can differ (dataset shift) | Peters, Janzing, Schölkopf, *Elements of Causal Inference*, p.94 (covariate shift) | Birds test is a deliberate shift (focal calls to soundscapes); MIMII tests a new machine and -6 dB noise |
| Bootstrap for performance uncertainty | Han, Kamber, Pei, p.408 | Grouped bootstrap (resampling whole recordings/patients), 90% intervals |
