"""Evaluate an agent greedily on the frozen eval seeds; one CSV row per (agent, fold, level)."""
import argparse
import csv
import time

from twc_rl.baselines import GoldAgent, RandomAgent
from twc_rl.env import TWCEnv
from twc_rl.evaluate import evaluate, load_eval_seeds

p = argparse.ArgumentParser()
p.add_argument("--agent", choices=["random", "gold", "zeroshot", "checkpoint", "dqn"], required=True)
p.add_argument("--folds", nargs="+", default=["dev", "test"])
p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5])
p.add_argument("--n-seeds", type=int, default=200)
p.add_argument("--out", required=True)
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--checkpoint", help="ckpt.pt for --agent checkpoint, or the DQN .pt for --agent dqn")
a = p.parse_args()

if a.agent == "zeroshot":
    from twc_rl.policy import LLMPolicy
    llm = LLMPolicy(a.model)  # fresh LoRA has B=0: exactly the base model
if a.agent == "checkpoint":
    from twc_rl.policy import LLMPolicy
    from twc_rl.train import load_checkpoint
    state = load_checkpoint(a.checkpoint)["lora_state"]
    llm = LLMPolicy(a.model, value_head=any(k.startswith("value_head") for k in state))
    llm.load_lora_state(state)
if a.agent == "dqn":
    from twc_rl.dqn import DQNAgent
    dqn = DQNAgent.load(a.checkpoint)
seeds = load_eval_seeds()
keys = ["success_rate", "mean_steps_solved", "mean_score", "repeated_actions_per_episode"]
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, ["agent", "fold", "level", *keys, "n_seeds"])
    w.writeheader()
    for fold in a.folds:
        for level in a.levels:
            env = TWCEnv(level, fold)
            agent = {"random": lambda: RandomAgent(0), "gold": lambda: GoldAgent(env),
                     "zeroshot": lambda: llm, "checkpoint": lambda: llm, "dqn": lambda: dqn}[a.agent]()
            ss = (env.seeds()[:200] if fold == "train" else seeds[fold][level])[: a.n_seeds]
            t0 = time.time()
            r = evaluate(agent, lambda lv, fd: env, level, fold, ss)
            w.writerow({"agent": a.agent, "fold": fold, "level": level, **r, "n_seeds": len(ss)})
            f.flush()
            print(f"{a.agent} {fold} L{level}: {r} ({(time.time() - t0) / len(ss):.2f}s/episode)", flush=True)
