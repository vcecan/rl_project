# Kaggle runbook

Full zero-shot dev evaluation (200 seeds per level, GPU):

```
python scripts/eval.py --agent zeroshot --folds dev --levels 1 2 3 4 5 --n-seeds 200 --out results/m0_zeroshot.csv
```

The frozen seeds are in `data/eval_seeds.json` (regenerate with `python scripts/freeze_seeds.py`; needs Java).
