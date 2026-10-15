"""python -m astspec <command> [domains...]

  fetch    [esc50 mimii icbhi birds]   download raw data
  prepare  [domains]                   build 16 kHz clips + index with the honest split
  baseline [domains]                   MFCC statistics + logistic regression
  probe    [domains]                   frozen AudioSet AST embeddings + logistic regression
  layers   [domains]                   frozen probe on each of the 13 AST layers; best layer chosen on val
  curve    [domains]                   label-efficiency curve (k labelled sources per class)
  anomaly                              MIMII trained on normal sounds only (DCASE setting)
  cpu      [domains]                   everything that runs without a GPU, in order
  finetune [domains]                   full AST fine-tune (GPU strongly advised)
  table                                headline + macro P/R/F1 for every result on disk
"""
import json
import sys

from . import config


def main():
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print(__doc__)
        return
    cmd, domains = sys.argv[1], sys.argv[2:] or list(config.DOMAINS)
    if cmd == "fetch":
        from . import fetch
        for d in domains:
            fetch.FETCH[d]()
    elif cmd == "prepare":
        from . import prepare
        for d in domains:
            getattr(prepare, d)()
    elif cmd in {"baseline", "probe"}:
        from . import probe
        for d in domains:
            probe.run(d, "mfcc" if cmd == "baseline" else "ast")
    elif cmd == "layers":
        from . import layers
        for d in domains:
            layers.run(d)
            layers.best_layer_scores(d)
    elif cmd == "curve":
        from . import curve
        for d in domains:
            curve.run(d)
    elif cmd == "anomaly":
        from . import anomaly
        anomaly.run()
    elif cmd == "cpu":
        from . import anomaly, curve, layers, probe
        for d in domains:
            if not (config.CLIPS / d / "index.csv").exists():
                print(f"skip {d}: not prepared")
                continue
            probe.run(d, "mfcc")
            probe.run(d, "ast")
            layers.run(d)
            layers.best_layer_scores(d)
            curve.run(d)
            if d == "mimii":
                anomaly.run()
    elif cmd == "finetune":
        from . import finetune
        for d in domains:
            finetune.run(d)
    elif cmd == "table":
        from . import evaluate
        for p in sorted(config.RESULTS.glob("*.json")):
            res = json.loads(p.read_text())
            if "method" in res:                      # curve/layer files hold sweeps, not one scored model
                print(evaluate.headline(res))
    else:
        sys.exit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    main()
