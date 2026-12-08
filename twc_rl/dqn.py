"""Bag-of-words DQN baseline: Q(s, a) = MLP([bow(obs text + inventory); bow(action)])."""
import random
import re
import zlib
from collections import deque

import torch
import torch.nn.functional as F
from torch import nn

DIM = 2048


def _sparse(text: str, dim: int = DIM) -> tuple[list[int], list[float]]:
    counts: dict[int, int] = {}
    for w in re.findall(r"\S+", text.lower()):
        i = zlib.crc32(w.encode()) % dim
        counts[i] = counts.get(i, 0) + 1
    return list(counts), [float(c) for c in counts.values()]


def _dense(items: list, dim: int = DIM) -> torch.Tensor:
    out = torch.zeros(len(items), dim)
    for r, (idx, cnt) in enumerate(items):
        out[r, idx] = torch.tensor(cnt)
    return out


def bow(text: str, dim: int = DIM) -> torch.Tensor:
    return _dense([_sparse(text, dim)], dim)[0]


def _state_text(obs) -> str:
    return obs.text + " " + obs.inventory


class QNet(nn.Sequential):
    def __init__(self, dim: int = DIM, hidden: int = 256):
        super().__init__(nn.Linear(2 * dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, s, a):  # s, a: (n, dim)
        return super().forward(torch.cat([s, a], dim=1)).squeeze(1)


class DQNAgent:
    def __init__(self, eps: float = 0.05, seed: int = 0):
        self.q, self.eps, self.rng = QNet(), eps, random.Random(seed)

    def q_values(self, obs) -> torch.Tensor:
        s = bow(_state_text(obs)).expand(len(obs.actions), -1)
        with torch.no_grad():
            return self.q(s, _dense([_sparse(a) for a in obs.actions]))

    def act(self, prompt, actions, greedy, obs=None):
        if not greedy and self.rng.random() < self.eps:
            return self.rng.randrange(len(actions)), 0.0, None
        return int(self.q_values(obs).argmax()), 0.0, None

    def save(self, path) -> None:
        torch.save(self.q.state_dict(), path)

    @classmethod
    def load(cls, path) -> "DQNAgent":
        agent = cls()
        agent.q.load_state_dict(torch.load(path))
        return agent


def train_dqn(env_factory, steps: int, seed: int, level: int = 1, replay: int = 50_000, batch: int = 64,
              sync: int = 500, lr: float = 1e-3, gamma: float = 0.99) -> DQNAgent:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    env = env_factory(level, "train")
    agent = DQNAgent(seed=seed)
    target = QNet()
    target.load_state_dict(agent.q.state_dict())
    opt = torch.optim.Adam(agent.q.parameters(), lr=lr)
    buf = deque(maxlen=replay)  # (state, action, reward, next_state, next_actions, terminal), all sparse
    decay = max(1, min(50_000, steps // 2))
    seeds, obs = env.seeds(), None
    for t in range(steps):
        if obs is None or obs.done:
            obs = env.reset(rng.choice(seeds))
        eps = max(0.05, 1.0 - 0.95 * t / decay)
        i = rng.randrange(len(obs.actions)) if rng.random() < eps else int(agent.q_values(obs).argmax())
        nxt, r = env.step(obs.actions[i])
        buf.append((_sparse(_state_text(obs)), _sparse(obs.actions[i]), r, _sparse(_state_text(nxt)),
                    [_sparse(a) for a in nxt.actions], nxt.done and not nxt.truncated))
        obs = nxt
        if len(buf) >= batch:
            b = rng.sample(buf, batch)
            s, a = _dense([x[0] for x in b]), _dense([x[1] for x in b])
            r_t = torch.tensor([x[2] for x in b])
            live = torch.tensor([0.0 if x[5] else 1.0 for x in b])
            na = [x[4] for x in b]
            seg = torch.tensor([j for j, acts in enumerate(na) for _ in acts], dtype=torch.long)
            ns = _dense([x[3] for x in b])[seg]
            with torch.no_grad():  # max over each sample's own next valid actions; none -> 0
                qn = target(ns, _dense([c for acts in na for c in acts])) if len(seg) else torch.zeros(0)
                best = torch.zeros(batch).scatter_reduce_(0, seg, qn, "amax", include_self=False)
                y = r_t + gamma * live * best
            loss = F.smooth_l1_loss(agent.q(s, a), y)
            opt.zero_grad(); loss.backward(); opt.step()
        if (t + 1) % sync == 0:
            target.load_state_dict(agent.q.state_dict())
    return agent
