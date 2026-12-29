import copy
from collections import deque
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from twc_rl.semantic_memory import INITIAL, WIDTH, BUCKETS, SemanticMemory
from twc_rl.memory import N_FEATURES


@dataclass(frozen=True)
class Config:
    lr: float = 0.0001
    eps: float = 0.10
    final_eps: float = 0.025
    temp: float = 0.026
    scale: float = 0.02
    sync: int = 500
    every: int = 8
    batch: int = 48
    horizon: int = 3
    gamma: float = 0.99
    capacity: int = 10000
    residual: float = 0.12


class DuelingNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("prior", torch.tensor(list(INITIAL.values())))
        self.encoder = nn.Sequential(nn.Linear(WIDTH + 1, 48), nn.ReLU())
        self.advantage = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))
        self.value = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 1))
        self.lexicon = nn.Embedding(BUCKETS + 1, 1, padding_idx=0)
        nn.init.zeros_(self.lexicon.weight)
        nn.init.zeros_(self.advantage[-1].weight)
        nn.init.zeros_(self.advantage[-1].bias)

    def forward(self, x, mask):
        core = x[..., :WIDTH]
        # Without the classifier the last feature is a lexical ID.
        aux = x[..., -1:] if x.size(-1) == WIDTH + 6 else torch.zeros_like(core[..., :1])
        h = self.encoder(torch.cat([core, aux], -1))
        lex = self.lexicon(x[..., WIDTH : WIDTH + 5].long()).sum(-2).squeeze(-1)
        prior = core[..., N_FEATURES:] @ self.prior + 1.65 * aux.squeeze(-1)
        raw = self.advantage(h).squeeze(-1) + lex
        adv = self.cfg.scale * prior + self.cfg.residual * raw.tanh()
        count = mask.sum(1, keepdim=True)
        mean = (h * mask.unsqueeze(-1)).sum(1) / count
        peak = h.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        value = self.value(torch.cat((mean, peak), -1))
        q = value + adv - (adv * mask).sum(1, keepdim=True) / count
        return q.masked_fill(~mask, -torch.inf)


def padded(rows):
    x = pad_sequence(rows, batch_first=True)
    mask = torch.arange(x.size(1)) < torch.tensor([len(row) for row in rows])[:, None]
    return x, mask


def targets(reward, discount, online, target):
    best = target.gather(1, online.argmax(1, keepdim=True)).squeeze(1)
    return reward + discount * best.masked_fill(discount == 0, 0.0)


class Replay:
    def __init__(self, network, cfg, rng):
        self.write = 0
        self.net = network
        self.target = copy.deepcopy(network).requires_grad_(False)
        self.cfg, self.rng = cfg, rng
        self.optim = torch.optim.Adam(network.parameters(), lr=cfg.lr)
        self.buffer = []
        self.pending = deque()
        self.steps = self.updates = 0

    def observe(self, state, choice, reward, nxt):
        cfg = self.cfg
        self.steps += 1
        self.pending.append((state, choice, reward))
        while self.pending and (nxt is None or len(self.pending) >= cfg.horizon):
            ret = sum(t[2] * cfg.gamma**i for i, t in enumerate(self.pending))
            discount = cfg.gamma ** len(self.pending) if nxt is not None else 0.0
            x, a, _ = self.pending.popleft()
            # For terminal steps the placeholder state has zero discount.
            transition = (x, a, ret, nxt if nxt is not None else x, discount)
            if len(self.buffer) < cfg.capacity:
                self.buffer.append(transition)
            else:
                self.buffer[self.write] = transition
            self.write = (self.write + 1) % cfg.capacity
        if self.steps % cfg.every == 0 and len(self.buffer) >= cfg.batch:
            self.learn()
        if self.steps % cfg.sync == 0:
            self.target.load_state_dict(self.net.state_dict())

    def learn(self):
        rows = self.rng.sample(self.buffer, self.cfg.batch)
        s, a, r, nxt, discount = zip(*rows)
        with torch.no_grad():
            nx = padded(nxt)
            target = self.target(*nx)
            online = self.net(*nx)
            y = targets(torch.tensor(r), torch.tensor(discount), online, target)
        pred = self.net(*padded(s))[torch.arange(len(a)), torch.tensor(a)]
        loss = F.smooth_l1_loss(pred, y)
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, error_if_nonfinite=True)
        self.optim.step()
        self.updates += 1


class Agent:
    def __init__(self, net, scores=None, transfer=None, cost=0.0, use_history=True):
        self.net, self.scores, self.transfer, self.cost = net, scores, transfer, cost
        self.use_history = use_history

    def new_memory(self):
        return SemanticMemory(self.scores, self.transfer, self.use_history)

    @torch.no_grad()
    def action_values(self, features):
        q = self.net(features[None], torch.ones((1, len(features)), dtype=torch.bool))[0]
        if self.cost:
            x = features
            bad = x[:, N_FEATURES + 8] + x[:, N_FEATURES + 1]
            moves = x[:, 4] * (4 * x[:, 7] - 1).clamp(min=0)
            q -= self.net.cfg.scale * (10 * bad + self.cost * moves)
        return q

    def choose(self, features, temperature=0.0):
        q = self.action_values(features)
        if temperature:
            return torch.multinomial((q / temperature).softmax(0), 1).item()
        return int(q.argmax())

    def act(self, prompt, actions, greedy, obs, features):
        return self.choose(features), 0.0, None
