"""Evaluate an agent greedily on the frozen eval seeds; one CSV row per (agent, fold, level)."""
import argparse
import csv
import time

from twc_rl.baselines import GoldAgent, RandomAgent
from twc_rl.env import TWCEnv
from twc_rl.evaluate import evaluate, load_eval_seeds

p = argparse.ArgumentParser()
p.add_argument("--agent", choices=["random", "gold", "zeroshot"], required=True)
p.add_argument("--folds", nargs="+", default=["dev", "test"])
p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5])
p.add_argument("--n-seeds", type=int, default=200)
p.add_argument("--out", required=True)
a = p.parse_args()

if a.agent == "zeroshot":
    from twc_rl.policy import LLMPolicy
    llm = LLMPolicy("Qwen/Qwen2.5-0.5B-Instruct")  # fresh LoRA has B=0: exactly the base model
seeds = load_eval_seeds()
keys = ["success_rate", "mean_steps_solved", "mean_score", "repeated_actions_per_episode"]
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, ["agent", "fold", "level", *keys, "n_seeds"])
    w.writeheader()
    for fold in a.folds:
        for level in a.levels:
            env = TWCEnv(level, fold)
            agent = {"random": lambda: RandomAgent(0), "gold": lambda: GoldAgent(env),
                     "zeroshot": lambda: llm}[a.agent]()
            ss = seeds[fold][level][: a.n_seeds]
            t0 = time.time()
            r = evaluate(agent, lambda lv, fd: env, level, fold, ss)
            w.writerow({"agent": a.agent, "fold": fold, "level": level, **r, "n_seeds": len(ss)})
            f.flush()
            print(f"{a.agent} {fold} L{level}: {r} ({(time.time() - t0) / len(ss):.2f}s/episode)", flush=True)
