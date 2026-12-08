# Kaggle runbook

Full zero-shot dev evaluation (200 seeds per level, GPU):

```
python scripts/eval.py --agent zeroshot --folds dev --levels 1 2 3 4 5 --n-seeds 200 --out results/m0_zeroshot.csv
```

The frozen seeds are in `data/eval_seeds.json` (regenerate with `python scripts/freeze_seeds.py`; needs Java).

M1 training run (REINFORCE with running baseline, L1, 300 updates; rerun the same command to resume from `runs/m1_l1/ckpt.pt`):

```
python scripts/train.py --algo reinforce_baseline --level 1 --updates 300 --out runs/m1_l1
```

Then evaluate the checkpoint against the zero-shot row:

```
python scripts/eval.py --agent checkpoint --checkpoint runs/m1_l1/ckpt.pt --folds dev --levels 1 --out results/m1_l1.csv
```

`notebooks/train_kaggle.ipynb` runs the training command.

E1 algorithm comparison (L3, 4 algos x seeds 0 and 1; rerun a command to resume). REINFORCE's 300 updates are kept for
every algo so the runs share a budget; resize once `seconds` from `runs/m1_l1/log.csv` is known:

```
for s in 0 1; do
  for a in reinforce reinforce_baseline grpo ppo; do
    python scripts/train.py --algo $a --level 3 --updates 300 --seed $s --out runs/e1_${a}_s$s
  done
done
python scripts/plot.py --runs runs/e1_* --metric success_rate --out figures/e1.png
```

GRPO and PPO use 2 epochs per update by default (`--epochs` overrides); `--eval-every` defaults to 100.
Add `--file eval.csv` to the plot command to plot the dev evaluations instead.
