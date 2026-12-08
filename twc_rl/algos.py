import statistics

import torch

from twc_rl.rollout import Episode


def discounted_returns(rewards: list[float], gamma: float) -> list[float]:
    out, g = [], 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    return out[::-1]


def reinforce_advantages(ep: Episode, gamma: float, baseline: float) -> list[float]:
    return [g - baseline for g in discounted_returns([s.reward for s in ep.steps], gamma)]


def grpo_advantages(group: list[Episode], eps: float = 1e-6) -> list[list[float]] | None:
    returns = [sum(s.reward for s in e.steps) for e in group]
    if len(set(returns)) == 1:
        return None
    mean, std = statistics.fmean(returns), statistics.pstdev(returns)
    return [[(R - mean) / (std + eps)] * len(e.steps) for R, e in zip(returns, group)]


def gae(ep: Episode, gamma: float, lam: float) -> tuple[list[float], list[float]]:
    values = [s.value for s in ep.steps]
    nxt = ep.last_value if ep.steps[-1].truncated else 0.0
    adv, running = [], 0.0
    for t in reversed(range(len(ep.steps))):
        delta = ep.steps[t].reward + gamma * nxt - values[t]
        running = delta + gamma * lam * running
        adv.append(running)
        nxt = values[t]
    adv.reverse()
    return adv, [a + v for a, v in zip(adv, values)]


def clipped_pg_loss(new_logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, clip_eps: float = 0.2) -> torch.Tensor:
    ratio = (new_logp - old_logp).exp()
    return -torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv).mean()
