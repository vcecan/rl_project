"""Plot one metric against update, one line per run dir: python scripts/plot.py --runs runs/e1_* --metric success_rate --out figures/e1.png"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True, help="run dirs, or eval result CSVs with --bars")
p.add_argument("--bars", action="store_true", help="grouped bars of success_rate (mean over levels) per agent x fold")
p.add_argument("--metric", default="success_rate")
p.add_argument("--file", default="log.csv", choices=["log.csv", "eval.csv"])
p.add_argument("--arms", action="store_true", help="plot the chosen level per update instead of --metric")
p.add_argument("--out", required=True)
a = p.parse_args()
if a.bars:
    import collections
    acc = collections.defaultdict(list)
    for f in a.runs:
        for r in csv.DictReader(open(f)):
            acc[(r["agent"], r["fold"])].append(float(r["success_rate"]))
    agents = list(dict.fromkeys(k[0] for k in acc))
    folds = list(dict.fromkeys(k[1] for k in acc))
    for j, fold in enumerate(folds):
        plt.bar([i + j * 0.8 / len(folds) for i in range(len(agents))],
                [sum(acc[(g, fold)]) / len(acc[(g, fold)]) if acc[(g, fold)] else 0 for g in agents],
                0.8 / len(folds), label=fold)
    plt.xticks([i + 0.4 - 0.4 / len(folds) for i in range(len(agents))], agents)
    plt.ylabel("success_rate (mean over levels)"); plt.legend()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(a.out, dpi=150)
    raise SystemExit
for run in a.runs:
    metric = "level" if a.arms else a.metric
    rows = [r for r in csv.DictReader(open(Path(run) / a.file)) if r.get(metric)]
    xs, ys = [int(r["update"]) for r in rows], [float(r[metric]) for r in rows]
    plt.step(xs, ys, where="post", label=Path(run).name, alpha=0.7) if a.arms else plt.plot(xs, ys, label=Path(run).name)
plt.xlabel("update"); plt.ylabel("level" if a.arms else a.metric); plt.legend()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(a.out, dpi=150)
