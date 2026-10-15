# TODO

## Running now (CPU)
- [x] ESC-50 frozen probe: 0.932 test accuracy; label curve: 0.90 at 5 sources/class
- [x] Frozen-AST embeddings + CPU stage for icbhi, birds
- [ ] MIMII pump + valve at 6 dB and -6 dB (Zenodo ~0.7 MB/s per file; resumable), then `prepare mimii` and `cpu mimii` (includes normal-only anomaly)
- [x] README results and blog findings 2-4 filled; findings 5 (MIMII), 6 (GPU) and the decision guide still pending

## When back at the workstation (GPU: NVIDIA driver/library mismatch)
- [ ] Reboot, or `sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia && sudo modprobe nvidia`; check `nvidia-smi`
- [ ] `python -m astspec finetune` for every domain; 3 seeds each, report the spread
- [ ] Partial fine-tune (last 2-4 blocks; LoRA) and linear-probe-then-fine-tune (Kumar et al. 2022)
- [ ] Fine-tuned points on the label-efficiency curve (k = 5, 25, all)

## Analysis
- [ ] Results table: specialisation gain = fine-tune - probe, per domain, with paired grouped bootstrap
- [ ] MIMII: pump vs valve, 6 dB vs -6 dB on the unseen machine; confusion matrices at the val threshold
- [ ] Birds: per-species F1 and the empty-window false-alarm rate on soundscapes
- [ ] Lungs: Se/Sp alongside the published Patch-Mix numbers (note our split differs)
- [x] Walkthrough notebook (executed, `notebooks/walkthrough.ipynb`; rebuild with `notebooks/build_walkthrough.py`): splits, class balance, spectrograms, results, val-vs-field, label curves; MIMII section fills once processed

## Optional
- [ ] MIMII fan and slider (another ~35 GB)
- [ ] Official ICBHI 60/40 split if the list can be obtained, for digit-comparable scores

## Ship
- [ ] Blog draft
- [ ] Push to GitHub as private; public after proofreading
