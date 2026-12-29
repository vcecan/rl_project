import argparse
import csv
import random
import time
from pathlib import Path
from statistics import mean

import torch

from twc_rl.dqn_plus import Agent, Config, DuelingNet, Replay
from twc_rl.env import TWCEnv
from twc_rl.rollout import Episode, Step
from twc_rl.semantic_memory import ROOT, read_scores
from twc_rl.transfer import Transfer, test_features


def checkpoint(mode, seed):
    folder = "slow" if mode == "full" else mode
    return Path("runs/dqn_plus") / folder / str(seed) / "180.pt"


def train(seed, path, blocks=180, mode="full"):
    cfg = Config()
    torch.manual_seed(seed)
    rng, eps_rng = random.Random(seed), random.Random(seed + 91)
    scores = read_scores(ROOT, "train")
    aux = Transfer(ROOT, scores, seed) if mode != "no_aux" else None
    net = DuelingNet(cfg)
    agent = Agent(net, scores, {} if aux else None, use_history=mode != "no_memory")
    learner = Replay(net, cfg, random.Random(seed + 31))
    env = TWCEnv(5, "train", generate_gold=False)
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True)
    valid = env.seeds()
    start = time.monotonic()
    try:
        with (folder / "train.csv").open("w", newline="") as out:
            log = csv.writer(out)
            log.writerow(["block", "games", "steps", "updates", "epsilon", "success", "score", "seconds"])
            for block in range(1, blocks + 1):
                group = rng.sample(valid, 2)
                epsilon = max(cfg.final_eps, cfg.eps - (cfg.eps - cfg.final_eps) * (block - 1) / 120)
                episodes = []
                for game in group * 4:
                    obs = env.reset(game)
                    mem = agent.new_memory()
                    x = mem.features(obs)
                    steps = []
                    while not obs.done:
                        i = (
                            eps_rng.randrange(len(obs.actions))
                            if eps_rng.random() < epsilon
                            else agent.choose(x, cfg.temp)
                        )
                        action = obs.actions[i]
                        nxt, reward = env.step(action)
                        reward += 0.5 * (nxt.score >= 1.0)
                        mem.update(obs, action, nxt)
                        nx = None if nxt.done else mem.features(nxt)
                        learner.observe(x, i, reward, nx)
                        steps.append(Step("", obs.actions, i, 0.0, None, reward, nxt.done, nxt.truncated))
                        x, obs = nx, nxt
                    episodes.append(Episode(5, game, steps, obs.score >= 1, obs.score, None))
                if aux:
                    agent.transfer = aux.update(episodes)
                log.writerow(
                    [
                        block,
                        " ".join(map(str, group)),
                        learner.steps,
                        learner.updates,
                        epsilon,
                        mean(e.success for e in episodes),
                        mean(e.score for e in episodes),
                        round(time.monotonic() - start, 2),
                    ]
                )
        torch.save(dict(net=net.state_dict(), aux=aux.state() if aux else None, mode=mode), path)
    finally:
        env.close()


def load(path, scores=None):
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = DuelingNet(Config())
    net.load_state_dict(state["net"])
    transfer = test_features(ROOT, "test", state["aux"]) if state["aux"] else None
    history = state.get("mode", "full") != "no_memory"
    return Agent(
        net.eval(), scores or read_scores(ROOT, "test"), transfer,
        cost=2.5 if history else 0.0, use_history=history,
    )


def main():
    from scripts.bench_l5 import evaluate, games

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    paths = []
    for seed in args.seeds:
        path = checkpoint("full", seed)
        if not path.exists():
            train(seed, path)
        paths.append(path)
    env = TWCEnv(5, "test", generate_gold=False)
    try:
        print("   SR20    SR50  Steps")
        evaluate(env, games(env), (load(path) for path in paths))
    finally:
        env.close()


if __name__ == "__main__":
    main()
