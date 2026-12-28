from collections import Counter
import re

import torch
from torch import nn

from twc_rl.env import Obs

VERBS = ("take", "put", "open", "close", "move", "other")
N_FEATURES = len(VERBS) + 13


def room(obs: Obs) -> str:
    match = re.search(r"You are in (?:the )?([^.\n]+)", obs.text)
    return match.group(1) if match else ""


def parse(action: str):
    verb, _, rest = action.partition(" ")
    item, _, dest = rest.rpartition(" in ") if verb == "put" else (rest, "", "")
    return verb, item, dest


class ActionMemory:

    def __init__(self, use_history=True):
        self.use_history = use_history
        self.visits = Counter()
        self.attempts = Counter()
        self.last_effect = {}
        self.placement = {}
        self.destinations = Counter()
        self.exits = {}
        self.last = None

    def update(self, obs, action, nxt):
        if not self.use_history:
            return
        here = room(obs)
        self.visits[here] += 1
        self.attempts[here, action] += 1
        change = (nxt.score > obs.score) - (nxt.score < obs.score)
        self.last_effect[here, action] = change
        verb, item, dest = parse(action)
        if verb == "put":
            self.placement[item] = change
            self.destinations[dest] += change
        elif verb == "move":
            self.exits[here, action] = room(nxt)
        self.last = action

    def features(self, obs):
        here = room(obs)
        held = {parse(a)[1] for a in obs.actions if a.startswith("put ")}
        rows = []
        for action in obs.actions:
            verb, item, dest = parse(action)
            kind = verb if verb in VERBS else "other"
            n = self.attempts[here, action]
            target = self.exits.get((here, action))
            rows.append(
                [
                    *(float(kind == v) for v in VERBS),
                    float(n > 0),
                    min(n, 4) / 4,
                    self.last_effect.get((here, action), 0),
                    self.placement.get(item, 0),
                    min(1, max(-1, self.destinations[dest])),
                    float(action == self.last),
                    float(target is not None),
                    min(self.visits[target], 10) / 10,
                    float(bool(set(item.split()) & set(dest.split()))),
                    len(held) / 4,
                    obs.score,
                    float(bool(held)),
                    min(self.visits[here], 10) / 10,
                ]
            )
        return torch.tensor(rows, dtype=torch.float32)


class MemoryPolicy(nn.Module):
    def __init__(self, use_history=True):
        super().__init__()
        self.use_history = use_history
        self.encoder = nn.Sequential(nn.Linear(N_FEATURES, 48), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1))
        self.critic = nn.Sequential(nn.Linear(96, 32), nn.Tanh(), nn.Linear(32, 1))

    def new_memory(self):
        return ActionMemory(self.use_history)

    def forward(self, features, mask=None):
        h = self.encoder(features)
        logits = self.actor(h).squeeze(-1)
        if mask is None:
            avg, peak = h.mean(-2), h.amax(-2)
        else:
            logits = logits.masked_fill(~mask, -torch.inf)
            valid = mask.unsqueeze(-1)
            avg = (h * valid).sum(-2) / valid.sum(-2)
            peak = h.masked_fill(~valid, -torch.inf).amax(-2)
        return logits, self.critic(torch.cat([avg, peak], -1)).squeeze(-1)

    @torch.no_grad()
    def act(self, prompt, actions, greedy, obs, features):
        logits, value = self(features)
        logp = logits.log_softmax(-1)
        i = int(logp.argmax() if greedy else torch.multinomial(logp.exp(), 1).item())
        return i, logp[i].item(), value.item()
