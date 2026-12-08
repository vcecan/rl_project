# Kaggle runbook

## Colab

`notebooks/train_colab.ipynb` (Open in Colab from GitHub, T4 runtime): mounts Drive, clones the repo, installs Java
and the package, and symlinks `runs/` and `results/` to `MyDrive/rl_project/`. Every command below then works as
written, and checkpoints survive disconnects: after a drop, rerun cells 1-2 and the same train command to resume.
Keep the tab open (idle sessions disconnect). Colab's free GPU time is not a fixed quota, so long runs may be
throttled; `--ckpt-every 10` keeps the loss per drop small.

## Kaggle

Before anything else on Kaggle, run `pytest -q` (needs Java; installed by the notebook): `from_pretrained(dtype=)` needs a
recent transformers (`pyproject.toml` pins `>=5.0`).

Full zero-shot dev evaluation (200 seeds per level, GPU):

```
python scripts/eval.py --agent zeroshot --folds dev --levels 1 2 3 4 5 --n-seeds 200 --out results/m0_zeroshot.csv
```

The frozen seeds are in `data/eval_seeds.json` (regenerate with `python scripts/freeze_seeds.py`; needs Java).

M1 training run (REINFORCE with running baseline, L1, 300 updates; rerun the same command to resume from `runs/m1_l1/ckpt.pt`):

```
python scripts/train.py --algo reinforce_baseline --level 1 --updates 300 --ckpt-every 10 --out runs/m1_l1
```

Then evaluate the checkpoint against the zero-shot row:

```
python scripts/eval.py --agent checkpoint --checkpoint runs/m1_l1/ckpt.pt --folds dev --levels 1 --out results/m1_l1.csv
```

`--model` (default Qwen2.5-0.5B-Instruct) selects the base model for `zeroshot` and `checkpoint` evals.

`notebooks/train_kaggle.ipynb` runs the training command.

Kaggle sessions (<= 12 h) lose `runs/` unless it is persisted, and the default `--ckpt-every 100` means up to 100 updates
of lost work. Use `--ckpt-every 10` (or 20) on Kaggle. To resume across sessions: Save Version (Save & Run All) so the
notebook's `/kaggle/working/runs` becomes that version's output; in the next session add it under Input (notebook
output or a dataset made from it); the notebook's resume cell copies `runs/` back from
`/kaggle/input/<name>/rl_project/runs` before the train command reruns. Alternatively point `--out` at a persisted path.

Budget: runs x updates x s/update must fit Kaggle's ~30 h/week GPU quota. Measured on MPS (`docs/m1_timing.md`): about
160-210 s per REINFORCE update (16 episodes), GRPO/PPO about 2x; E1 alone (8 runs x 300 updates) is far above 30 h at
that speed. T4 speed is unmeasured: size from the `seconds` column of the first session's `log.csv`.

E1 algorithm comparison (L3, 4 algos x seeds 0 and 1; rerun a command to resume). REINFORCE's 300 updates are kept for
every algo so the runs share a budget; resize once `seconds` from `runs/m1_l1/log.csv` is known:

```
for s in 0 1; do
  for a in reinforce reinforce_baseline grpo ppo; do
    python scripts/train.py --algo $a --level 3 --updates 300 --seed $s --out runs/e1_${a}_s$s
  done
done
python scripts/plot.py --runs runs/e1_* --metric success_rate --out figures/e1.png
# level-matched final eval on the 200 frozen dev seeds
for r in runs/e1_*; do
  python scripts/eval.py --agent checkpoint --checkpoint $r/ckpt.pt --folds dev --levels 3 --out results/$(basename $r).csv
done
```

GRPO and PPO use 2 epochs per update by default (`--epochs` overrides); `--eval-every` defaults to 100.
Add `--file eval.csv` to the plot command to plot the dev evaluations instead.

E2 curriculum comparison (5 curricula x seeds 0 and 1; rerun a command to resume). Set `ALGO` to the best algo from E1
(`reinforce`, `reinforce_baseline`, `grpo` or `ppo`); the `ALGO=...` line is a placeholder, not a valid value:

```
ALGO=...
for s in 0 1; do
  for c in fixed uniform schedule ucb thompson; do
    python scripts/train.py --algo $ALGO --curriculum $c --level 3 --updates 300 --seed $s --out runs/e2_${c}_s$s
  done
done
# level-matched final eval of every curriculum on all levels
for r in runs/e2_*; do
  python scripts/eval.py --agent checkpoint --checkpoint $r/ckpt.pt --folds dev --levels 1 2 3 4 5 --out results/$(basename $r).csv
done
python scripts/plot.py --runs runs/e2_* --arms --out figures/e2_arms.png
python scripts/plot.py --runs runs/e2_* --metric success_rate --out figures/e2.png
```

`fixed` trains on `--level` (3 here); the other curricula choose among L1-L5 each update. Add `--file eval.csv` to
plot dev evaluations, which run on the level chosen at that update.

E3 generalization (seen `train` vs unseen `test`). `--folds train` uses the first 200 train seeds. The DQN trains on CPU
in minutes (one per level, `runs/dqn_l{L}.pt`). DQN (L1-L3) and random rows:

```
for L in 1 2 3; do
  python scripts/train_dqn.py --level $L --steps 30000 --seed 0 --out runs/dqn_l$L.pt
  python scripts/eval.py --agent dqn --checkpoint runs/dqn_l$L.pt --folds train dev test --levels $L --out runs/e3_dqn_l$L.csv
done
(cat runs/e3_dqn_l1.csv; tail -qn +2 runs/e3_dqn_l2.csv runs/e3_dqn_l3.csv) > results/e3_dqn.csv
python scripts/eval.py --agent random --folds train dev test --out results/e3_random.csv
```

The other agents' rows follow. Set `CKPT` to the best E1/E2 checkpoint (placeholder, not a valid value):

```
CKPT=...
python scripts/eval.py --agent zeroshot --folds train dev test --out results/e3_zeroshot.csv
python scripts/eval.py --agent checkpoint --checkpoint $CKPT --folds train dev test --out results/e3_best.csv
python scripts/plot.py --bars --runs results/e3_random.csv results/e3_dqn.csv results/e3_zeroshot.csv results/e3_best.csv --out figures/e3.png
```

The bars average success over the levels present in every input CSV (shown in the title); missing agent x fold pairs
get no bar.

Optional E4 (1.5B model, best setup, 1 seed). It may run out of memory on a T4; if it does, record that and stop:

```
python scripts/train.py --model Qwen/Qwen2.5-1.5B-Instruct --algo $ALGO --level 3 --updates 300 --seed 0 --out runs/e4_1p5b
python scripts/eval.py --agent checkpoint --model Qwen/Qwen2.5-1.5B-Instruct --checkpoint runs/e4_1p5b/ckpt.pt --folds dev --levels 3 --out results/e4_1p5b.csv
```
