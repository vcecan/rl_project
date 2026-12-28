import argparse
import csv
import random
import time
from pathlib import Path
from statistics import mean

import torch

from scripts.bench_l5 import evaluate, games
from scripts.train_l5 import ROOT
from twc_rl.dqn_plus import Agent, Config, DuelingNet, Replay
from twc_rl.env import TWCEnv
from twc_rl.rollout import Episode, Step
from twc_rl.semantic_memory import read_scores
from twc_rl.transfer import Transfer, test_features


def train(seed, path, blocks=180):
    cfg = Config()
    torch.manual_seed(seed)
    rng, eps_rng = random.Random(seed), random.Random(seed + 91)
    scores = read_scores(ROOT, "train")
    aux = Transfer(ROOT, scores, seed)
    net = DuelingNet(cfg)
    agent = Agent(net, scores, {})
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
        torch.save(dict(net=net.state_dict(), aux=aux.state()), path)
    finally:
        env.close()


def load(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = DuelingNet(Config())
    net.load_state_dict(state["net"])
    transfer = test_features(ROOT, "test", state["aux"])
    return Agent(net.eval(), read_scores(ROOT, "test"), transfer, cost=2.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    paths = []
    for seed in args.seeds:
        path = Path("runs/dqn_plus/slow") / str(seed) / "180.pt"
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
