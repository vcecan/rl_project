"""Train the bag-of-words DQN baseline: python scripts/train_dqn.py --level 1 --steps 30000 --seed 0 --out runs/dqn_l1.pt"""
import argparse
import time
from pathlib import Path

from twc_rl.dqn import train_dqn
from twc_rl.env import TWCEnv

p = argparse.ArgumentParser()
p.add_argument("--level", type=int, default=1)
p.add_argument("--steps", type=int, default=30_000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
t0 = time.time()
agent = train_dqn(lambda lv, fd: TWCEnv(lv, fd), a.steps, a.seed, a.level)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
agent.save(a.out)
print(f"saved {a.out} ({time.time() - t0:.0f}s)")
