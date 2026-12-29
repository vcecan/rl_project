import argparse
import random
import time
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from scripts import dqn_l5
from twc_rl.algos import clipped_pg_loss, gae, grpo_advantages, reinforce_advantages
from twc_rl.env import TWCEnv
from twc_rl.rollout import collect
from twc_rl.semantic_memory import ROOT, SemanticPolicy, read_scores
from twc_rl.train import append_csv, save_checkpoint
from twc_rl.transfer import Transfer

UPDATES = 180
GROUP = 4


FOLDERS = {
    "full": Path("runs/transfer"),
    "no_aux": ROOT,
    "no_memory": Path("runs/bench_l5/no_memory"),
    "no_rl": Path("runs/bench_l5/no_rl"),
}
ALGORITHMS = ("reinforce", "reinforce_baseline", "grpo", "ppo", "dqn")


def algorithms(mode):
    return ("fixed",) if mode == "no_rl" else ALGORITHMS


def checkpoint(mode, seed, algo):
    if algo == "dqn":
        return dqn_l5.checkpoint(mode, seed)
    return FOLDERS[mode] / str(seed) / algo / "memory.pt"


def update(policy, optimizer, episodes, epochs=4, batch_size=128, *, algo="ppo", group_size=1, baseline=0.0):
    if algo == "ppo":
        adv, targets = zip(*(gae(ep, 0.99, 0.95) for ep in episodes))
        targets = torch.tensor([v for seq in targets for v in seq])
    elif algo == "grpo":
        if group_size < 2 or len(episodes) % group_size:
            raise ValueError("GRPO needs complete groups of at least two episodes")
        kept, adv = [], []
        for i in range(0, len(episodes), group_size):
            group = episodes[i : i + group_size]
            if len({(e.level, e.seed) for e in group}) != 1:
                raise ValueError("GRPO group mixes initial games")
            values = grpo_advantages(group)
            if values is not None:
                kept.extend(group)
                adv.extend(values)
        if not kept:
            return
        episodes = kept
    elif algo in ("reinforce", "reinforce_baseline"):
        b = baseline if algo == "reinforce_baseline" else 0.0
        adv = [reinforce_advantages(ep, 0.99, b) for ep in episodes]
    else:
        raise ValueError(algo)
    steps = [s for ep in episodes for s in ep.steps]
    n = len(steps)
    x = pad_sequence([s.features for s in steps], batch_first=True)
    mask = torch.arange(x.size(1)) < torch.tensor([len(s.actions) for s in steps])[:, None]
    choices = torch.tensor([s.chosen for s in steps])
    old = torch.tensor([s.logp for s in steps])
    adv = torch.tensor([a for seq in adv for a in seq])
    if algo == "ppo":
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    if algo.startswith("reinforce"):
        epochs, batch_size = 1, n
    for _ in range(epochs):
        for ix in torch.randperm(n).split(batch_size):
            logits, values = policy(x[ix], mask[ix])
            d = torch.distributions.Categorical(logits=logits)
            logp = d.log_prob(choices[ix])
            actor = (
                -(logp * adv[ix]).mean()
                if algo.startswith("reinforce")
                else clipped_pg_loss(logp, old[ix], adv[ix])
            )
            critic = (values - targets[ix]).square().mean() if algo == "ppo" else 0.0
            loss = actor + 0.5 * critic - 0.01 * d.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()


def train(mode, algo, seed, scores, updates=UPDATES):
    path = checkpoint(mode, seed, algo)
    if path.exists():
        return
    if algo == "dqn":
        return dqn_l5.train(seed, path, updates, mode)
    out = path.parent
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    policy = SemanticPolicy(scores, None if mode == "no_aux" else {})
    policy.use_history = mode != "no_memory"
    aux = Transfer(ROOT, scores, seed) if mode != "no_aux" else None
    optimizer = torch.optim.Adam(
        [
            dict(params=policy.encoder.parameters()),
            dict(params=policy.actor.parameters()),
            dict(params=policy.critic.parameters()),
            dict(params=[policy.prior], lr=0.01),
            dict(params=policy.lexicon.parameters(), lr=0.06),
        ],
        lr=0.003,
    )
    if aux:
        optimizer.add_param_group(dict(params=[policy.scale], lr=0.01))
    env = TWCEnv(5, "train", generate_gold=False)
    seeds = env.seeds()
    total, baseline = 0, 0.0
    start = time.monotonic()
    for i in range(1, updates + 1):
        games = rng.sample(seeds, 2)
        torch.manual_seed(seed * 1000000 + i)
        episodes = collect(policy, env, games, GROUP)
        for ep in episodes:
            if ep.success:
                ep.steps[-1].reward += 0.5
        total += sum(len(e.steps) for e in episodes)
        if mode != "no_rl":
            update(policy, optimizer, episodes, algo=algo, group_size=GROUP, baseline=baseline)
        if aux:
            policy.transfer = aux.update(episodes)
        mean_return = sum(sum(s.reward for s in e.steps) for e in episodes) / len(episodes)
        if algo == "reinforce_baseline":
            baseline = 0.9 * baseline + 0.1 * mean_return
        row = dict(
            update=i,
            env_steps=total,
            seconds=round(time.monotonic() - start, 2),
            mean_return=mean_return,
            success_rate=sum(e.success for e in episodes) / len(episodes),
        )
        append_csv(out / "log.csv", row)
    env.close()
    save_checkpoint(
        path,
        dict(
            policy=policy.state_dict(),
            algo=algo,
            seed=seed,
            update=updates,
            use_history=policy.use_history,
            transfer=aux.state() if aux else None,
        ),
    )
    print(mode, algo, seed, row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--modes", nargs="+", choices=FOLDERS, default=list(FOLDERS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    scores = read_scores(ROOT, "train")
    for mode in args.modes:
        for seed in args.seeds:
            for algo in algorithms(mode):
                train(mode, algo, seed, scores)


if __name__ == "__main__":
    main()
