# M1 timing (local smoke, Apple MPS, fp32)

Command (real Qwen2.5-0.5B-Instruct, LoRA r=16):

```
python scripts/train.py --algo reinforce_baseline --level 1 --updates 3 --eval-every 3 \
    --seeds-per-update 1 --group-size 4 --out runs/smoke_l1
```

| update | episodes | env steps | success | seconds |
|---|---|---|---|---|
| 1 | 4 | 200 (all truncated at 50) | 0.00 | 52.3 |
| 2 | 4 | ~160 | 0.25 | 47.1 |
| 3 | 4 | ~85 | 0.75 | 28.1 |

- Training (rollout + one backward per step): about 0.26 s per env step, so a 50-step truncated episode costs about 13 s.
  A mean of 42 s per 4-episode update works out to about 10 s per episode.
- Greedy eval of 50 dev seeds after update 3: about 170 s, so about 3.4 s per episode (no backward). Success 0.24.
- Checkpoint `ckpt.pt`: 106 MB (LoRA weights plus AdamW moments).

## Sizing the M1 run (defaults: 2 seeds x 8 episodes = 16 episodes per update)

At MPS speed, 16 episodes cost 16 x 10-13 s, about 160-210 s per update. 300 updates come to about 13-17 h, plus three
50-seed evals (about 3 min each). On a T4 with fp16 autocast this should be faster, but nobody has measured it yet.
Take the real seconds/update from the `seconds` column of `runs/m1_l1/log.csv` after the first Kaggle session and
size E1/E2 as runs x updates x seconds. Episodes get shorter as success rises, so early updates are the slowest.

## GRPO and PPO smoke (L1, `--updates 2 --seeds-per-update 1 --group-size 4 --eval-every 2`, MPS)

| algo | update 1 s | update 2 s | notes |
|---|---|---|---|
| grpo | 20.6 | 89.3 | update 1: all 4 episodes failed identically, group skipped, no backward |
| ppo | 110.9 | 103.4 | 2 epochs, value loss 2.47 then 0.29 |

A GRPO/PPO update costs about 2x REINFORCE per env step (2 epochs, one backward per step each). Sized for E1 in
`docs/kaggle_runbook.md`: 8 runs x 300 updates; the real G=8, 2-seed update is about 4x these smoke updates on MPS.
