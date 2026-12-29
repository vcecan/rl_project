import argparse
import random
from statistics import mean

import torch

from scripts import dqn_l5
from scripts.train_l5 import FOLDERS, algorithms, checkpoint
from twc_rl.env import TWCEnv
from twc_rl.evaluate import load_eval_seeds
from twc_rl.semantic_memory import ROOT, SemanticPolicy, read_scores
from twc_rl.transfer import test_features


def games(env):
    # Exclude the original test list and the three splits used in earlier experiments.
    pool = set(env.seeds()).difference(load_eval_seeds()["test"][5])
    for seed in (2027, 2028, 2029):
        pool.difference_update(random.Random(seed).sample(sorted(pool), 200))
    return sorted(pool)


def policy(mode, seed, algo, scores):
    path = checkpoint(mode, seed, algo)
    if algo == "dqn":
        return dqn_l5.load(path, scores)
    state = torch.load(path, map_location="cpu", weights_only=True)
    aux = state.get("transfer")
    transfer = test_features(ROOT, "test", aux) if aux else None
    agent = SemanticPolicy(scores, transfer)
    agent.use_history = mode != "no_memory"
    agent.load_state_dict(state["policy"])
    agent.revisit_cost = 2.5 if agent.use_history else 0.0
    return agent.eval()


def play(agent, env, game):
    obs = env.reset(game)
    memory = agent.new_memory()
    while not obs.done:
        features = memory.features(obs)
        i, _, _ = agent.act("", obs.actions, True, obs=obs, features=features)
        action = obs.actions[i]
        nxt, _ = env.step(action)
        memory.update(obs, action, nxt)
        obs = nxt
    return env.steps, obs.score >= 1


def evaluate(env, ids, agents):
    results = [play(agent, env, game) for agent in agents for game in ids]
    early = mean(won and steps <= 20 for steps, won in results)
    solved = mean(won for _, won in results)
    steps = mean(n for n, _ in results)
    print(f"{early:7.2%} {solved:7.2%} {steps:6.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--modes", nargs="+", choices=FOLDERS, default=list(FOLDERS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    env = TWCEnv(5, "test", generate_gold=False)
    try:
        ids = games(env)
        scores = read_scores(ROOT, "test")
        print(f"{'Model':12} {'Algorithm':20}    SR20    SR50  Steps")
        for mode in args.modes:
            for algo in algorithms(mode):
                print(f"{mode:12} {algo:20} ", end="")
                evaluate(env, ids, (policy(mode, seed, algo, scores) for seed in args.seeds))
    finally:
        env.close()


if __name__ == "__main__":
    main()
