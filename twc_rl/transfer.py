import math
from zlib import crc32

import torch
from torch import nn
from torch.nn import functional as F

from twc_rl.memory import parse
from twc_rl.semantic_memory import MODEL


def load_vectors(root, fold):
    data = torch.load(root / f"{fold}.pt", map_location="cpu", weights_only=True)
    if (data["model"], data["fold"]) != (MODEL, fold):
        raise ValueError("Wrong embedding model or split")
    return data["items"], data["vectors"]


def inputs(items, vectors, center):
    h = (vectors - center).reshape(len(items), 3, -1)
    h = F.normalize(h, dim=-1).flatten(1)
    words = torch.zeros(len(items), 512)
    for j, name in enumerate(items):
        for word in name.lower().split():
            words[j, crc32(word.encode()) % 512] = 1.0
    return torch.cat([h, words], 1)


def predict(items, x, places, weight, bias):
    logits = F.linear(x, weight, bias)
    values = (logits.log_softmax(1) + math.log(len(places))).clamp(-1.75, 3.5)
    return {(i, p): v for i, row in zip(items, values.tolist()) for p, v in zip(places, row)}


def test_features(root, fold, state):
    items, vectors = load_vectors(root, fold)
    x = inputs(items, vectors, state["center"])
    return predict(items, x, state["places"], state["weight"], state["bias"])


class Transfer:
    def __init__(self, root, scores, seed):
        self.items, vectors = load_vectors(root, "train")
        self.center = vectors.mean(0)
        self.x = inputs(self.items, vectors, self.center)
        self.places = sorted({p for i, p in scores})
        self.head = nn.Linear(self.x.shape[1], len(self.places))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=0.015)
        self.examples = []
        self.generator = torch.Generator().manual_seed(seed)

    def update(self, episodes):
        for ep in episodes:
            for step in ep.steps:
                verb, item, dest = parse(step.actions[step.chosen])
                if verb == "put" and step.reward > 0:
                    self.examples.append((self.items.index(item), self.places.index(dest)))
        if not self.examples:
            return {}
        for _ in range(3):
            ix = torch.randint(len(self.examples), (96,), generator=self.generator)
            rows, labels = zip(*(self.examples[j] for j in ix.tolist()))
            loss = F.cross_entropy(self.head(self.x[list(rows)]), torch.tensor(labels), label_smoothing=0.04)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        with torch.no_grad():
            return predict(self.items, self.x, self.places, self.head.weight, self.head.bias)

    def state(self):
        return dict(center=self.center, places=self.places, **self.head.state_dict())
