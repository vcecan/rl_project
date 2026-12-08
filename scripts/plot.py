"""Plot one metric against update, one line per run dir: python scripts/plot.py --runs runs/e1_* --metric success_rate --out figures/e1.png"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--metric", default="success_rate")
p.add_argument("--file", default="log.csv", choices=["log.csv", "eval.csv"])
p.add_argument("--arms", action="store_true", help="plot the chosen level per update instead of --metric")
p.add_argument("--out", required=True)
a = p.parse_args()
for run in a.runs:
    metric = "level" if a.arms else a.metric
    rows = [r for r in csv.DictReader(open(Path(run) / a.file)) if r.get(metric)]
    xs, ys = [int(r["update"]) for r in rows], [float(r[metric]) for r in rows]
    plt.step(xs, ys, where="post", label=Path(run).name, alpha=0.7) if a.arms else plt.plot(xs, ys, label=Path(run).name)
plt.xlabel("update"); plt.ylabel("level" if a.arms else a.metric); plt.legend()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(a.out, dpi=150)
