import json
import re
from pathlib import Path
from zlib import crc32

import torch
from torch import nn

from twc_rl.memory import ActionMemory, MemoryPolicy, N_FEATURES, parse, room

ROOT = Path("data/semantic")
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Feature order matches the action rows in SemanticMemory.
INITIAL = dict(
    take=4.0,
    undo=-10.0,
    put=1.0,
    opening=1.0,
    closing=-3.0,
    move=1.0,
    unseen=2.0,
    recent=-2.0,
    duplicate=-8.0,
    overlap=2.0,
    destination=1.3,
    location=0.55,
    open_affinity=0.65,
    exit_affinity=0.35,
)
WIDTH = N_FEATURES + len(INITIAL)
BUCKETS = 4096


def checkpoint(mode, seed, algo):
    return Path("runs/policies") / mode / str(seed) / f"{algo}.pt"


def read_scores(root, fold):
    data = json.loads((root / f"{fold}.json").read_text())
    if (data["model"], data["fold"]) != (MODEL, fold):
        raise ValueError("Wrong Qwen model or split")
    raw = {(i, p): v for i, p, v in data["scores"]}
    return {k: max(-4.0, min(4.0, v - raw["object", k[1]])) for k, v in raw.items()}


def lexical_ids(item, dest):
    keys = [dest] + [dest + "|" + w for w in item.lower().split()[:4]]
    ids = [1 + crc32(k.encode()) % BUCKETS for k in keys]
    return ids + [0] * (5 - len(ids))


class SemanticMemory(ActionMemory):
    def __init__(self, scores, transfer=None, use_history=True):
        super().__init__(use_history)
        self.scores = scores
        self.transfer = transfer
        self.held = set()
        self.departure = {}
        self.t = 0

    def update(self, obs, action, nxt):
        if not self.use_history:
            return
        super().update(obs, action, nxt)
        verb, item, _ = parse(action)
        self.t += 1
        if verb == "take":
            self.held.add(item)
        elif verb == "put":
            self.held.discard(item)
        elif verb == "move":
            self.departure[room(obs)] = self.t

    def features(self, obs):
        here = room(obs)
        adjacent = {d.lower(): r for d, r in re.findall(r"To the (\w+) you see the ([^.\n]+)\.", obs.text)}
        q = self.scores
        held = self.held
        if not self.use_history:
            held = {parse(a)[1] for a in obs.actions if a.startswith("put ")}
            held.update(re.findall(r"^\s*an? (.+)$", obs.inventory, re.MULTILINE))

        def affinity(place):
            return max((q[i, place] for i in held), default=0.0) if q is not None and place else 0.0

        rows = []
        for action in obs.actions:
            verb, item, dest = parse(action)
            take, put = verb == "take", verb == "put"
            opening, move = verb == "open", verb == "move"
            target = adjacent.get(item) if move else None
            repeat = self.attempts[here, action] > 0
            undo = take and self.placement.get(item) == 1
            overlap = put and bool(set(item.lower().split()) & set(dest.lower().split()))
            rows.append(
                [
                    take,
                    undo,
                    put,
                    opening,
                    verb == "close",
                    move,
                    self.use_history and move and target not in self.departure,
                    1 / (1 + self.t - self.departure[target]) if target in self.departure else 0.0,
                    repeat and (put or opening),
                    overlap,
                    q[item, dest] if put and q is not None else 0.0,
                    q[item, here] if put and q is not None else 0.0,
                    affinity(item) if opening else 0.0,
                    affinity(target),
                    *(lexical_ids(item, dest) if put else (0,) * 5),
                ]
            )
            if self.transfer is not None:
                value = 0.0
                if put:
                    value = self.transfer.get((item, dest), 0.0)
                elif opening:
                    value = 0.65 * max((self.transfer.get((i, item), 0.0) for i in held), default=0.0)
                rows[-1].append(value)
        extra = torch.tensor(rows, dtype=torch.float32)
        return torch.cat((super().features(obs), extra), dim=-1)


class SemanticPolicy(MemoryPolicy):
    def __init__(self, scores, transfer=None):
        super().__init__()
        self.scores = scores
        self.encoder[0] = nn.Linear(WIDTH, 48)
        self.prior = nn.Parameter(torch.tensor(list(INITIAL.values())))
        self.lexicon = nn.Embedding(BUCKETS + 1, 1, padding_idx=0)
        nn.init.zeros_(self.lexicon.weight)
        self.transfer = transfer
        if transfer is not None:
            self.scale = nn.Parameter(torch.tensor(1.65))
        self.revisit_cost = 0.0

    def new_memory(self):
        return SemanticMemory(self.scores, self.transfer, self.use_history)

    def forward(self, features, mask=None):
        x = features[..., :WIDTH]
        logits, values = super().forward(x, mask)
        bias = x[..., N_FEATURES:] @ self.prior
        lexical = self.lexicon(features[..., WIDTH : WIDTH + 5].long()).squeeze(-1).sum(-1)
        if self.transfer is not None:
            bias = bias + self.scale * features[..., -1]
        if self.revisit_cost:
            bad = x[..., N_FEATURES + 8] + x[..., N_FEATURES + 1]
            moves = x[..., 4] * (4 * x[..., 7] - 1).clamp(min=0)
            bias = bias - 10 * bad - self.revisit_cost * moves
        return logits + bias + lexical, values
