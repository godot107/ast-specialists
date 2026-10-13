# TODO

## Running now
- [ ] Frozen-AST embeddings for esc50, icbhi, birds (CPU, ~0.6 s/clip, `reports/embed.log`), then `python -m astspec probe esc50 icbhi birds`
- [ ] MIMII pump + valve downloads at 6 dB and -6 dB (Zenodo, ~0.7 MB/s per file; resumable), then `prepare mimii`, `baseline mimii`, `probe mimii`

## Blocked on the GPU (NVIDIA driver/library mismatch; needs a reboot or a module reload)
- [ ] `python -m astspec finetune` for every domain (CPU fallback works but ESC-50 is ~50 min/epoch)
- [ ] Seeds: 3 per domain for the fine-tune, report the spread

## Analysis
- [ ] Results table: specialisation gain = fine-tune - probe, per domain, with paired grouped bootstrap
- [ ] MIMII: pump vs valve, 6 dB vs -6 dB on the unseen machine; confusion matrices at the val threshold
- [ ] Birds: per-species F1 and the empty-window false-alarm rate on soundscapes
- [ ] Lungs: Se/Sp alongside the published Patch-Mix numbers (note our split differs)
- [ ] EDA notebook (executed): class balance, example spectrograms per domain, clip-length distributions

## Optional
- [ ] MIMII fan and slider (another ~35 GB)
- [ ] Official ICBHI 60/40 split if the list can be obtained, for digit-comparable scores

## Ship
- [ ] Blog draft
- [ ] Push to GitHub as private; public after proofreading
