import csv
import random
from statistics import mean

import torch

from twc_rl.dqn_plus import Agent, Config, DuelingNet, Replay
from twc_rl.env import TWCEnv
from twc_rl.rollout import Episode, Step
from twc_rl.semantic_memory import ROOT
from twc_rl.transfer import Transfer


def train(seed, path, scores, blocks, mode):
    cfg = Config()
    torch.manual_seed(seed)
    rng, eps_rng = random.Random(seed), random.Random(seed + 91)
    aux = Transfer(ROOT, scores, seed) if mode != "no_aux" else None
    net = DuelingNet(cfg)
    agent = Agent(net, scores, {} if aux else None, use_history=mode != "no_memory")
    learner = Replay(net, cfg, random.Random(seed + 31))
    env = TWCEnv(5, "train", generate_gold=False)
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True)
    valid = env.seeds()
    try:
        with path.with_suffix(".csv").open("w", newline="") as out:
            log = csv.writer(out)
            log.writerow(["block", "steps", "mean_return", "success"])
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
                returns = [sum(step.reward for step in ep.steps) for ep in episodes]
                log.writerow([block, learner.steps, mean(returns), mean(ep.success for ep in episodes)])
        torch.save(dict(weights=net.state_dict(), classifier=aux.state() if aux else None), path)
        print(path, learner.steps, "steps")
    finally:
        env.close()
