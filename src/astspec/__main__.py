"""python -m astspec <command> [domains...]

  fetch    [esc50 mimii icbhi birds]   download raw data
  prepare  [domains]                   build 16 kHz clips + index with the honest split
  baseline [domains]                   MFCC statistics + logistic regression
  probe    [domains]                   frozen AudioSet AST embeddings + logistic regression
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
    elif cmd == "finetune":
        from . import finetune
        for d in domains:
            finetune.run(d)
    elif cmd == "table":
        from . import evaluate
        for p in sorted(config.RESULTS.glob("*.json")):
            print(evaluate.headline(json.loads(p.read_text())))
    else:
        sys.exit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    main()
