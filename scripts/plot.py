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
p.add_argument("--out", required=True)
a = p.parse_args()
for run in a.runs:
    rows = [r for r in csv.DictReader(open(Path(run) / a.file)) if r.get(a.metric)]
    plt.plot([int(r["update"]) for r in rows], [float(r[a.metric]) for r in rows], label=Path(run).name)
plt.xlabel("update"); plt.ylabel(a.metric); plt.legend()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(a.out, dpi=150)
