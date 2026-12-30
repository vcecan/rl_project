import re
from functools import lru_cache
from zlib import crc32

import torch

from twc_rl.dqn_plus import Agent, Config, DuelingNet
from twc_rl.memory import parse
from twc_rl.semantic_memory import BUCKETS, ROOT, SemanticPolicy, checkpoint
from twc_rl.transfer import test_features

ALGORITHMS = ("reinforce", "grpo", "ppo", "dqn")
NAMES = ("REINFORCE", "GRPO", "PPO", "DQN")
MODES = {
    "plain": "RL only",
    "memory": "RL + memory",
    "priors": "RL + memory + priors",
    "no_aux": "RL + Qwen",
    "full": "RL + Qwen + classifier",
    "no_memory": "Full model without memory",
}
REFERENCES = {
    "zero": "Qwen zero-shot",
    "initial": "Fixed policy + Qwen",
    "no_rl": "Fixed policy + Qwen + classifier",
}
EXTRA = ("plain", "memory", "priors")


@lru_cache(maxsize=3)
def bundled(seed):
    return torch.load(f"data/policies/{seed}.pt", weights_only=True, map_location="cpu")


def available(mode, seed, reference="zero"):
    def present(key, name):
        return checkpoint(key, seed, name).is_file() or name in bundled(seed).get(key, {})

    return (reference != "no_rl" or present("no_rl", "fixed")) and all(
        present(mode, algo) for algo in ALGORITHMS
    )


def load_rl(mode, seed, algo, scores):
    path = checkpoint(mode, seed, algo)
    if path.is_file():
        state = torch.load(path, weights_only=True, map_location="cpu")
    else:
        state = bundled(seed)[mode][algo]
    if mode in EXTRA:
        scores = None
    aux = state["classifier"]
    transfer = test_features(ROOT, "test", aux) if aux else None
    history = mode not in ("plain", "no_memory")
    cost = 0.0 if mode in ("plain", "memory", "no_memory") else 2.5
    if algo == "dqn":
        hp = state.get("hp", {})
        net = DuelingNet(Config(temp=hp.get("temp", Config.temp), residual=hp.get("residual", Config.residual)))
        net.load_state_dict(state["weights"])
        return Agent(net.eval(), scores, transfer, cost, history)
    agent = SemanticPolicy(scores, transfer)
    agent.use_history = history
    agent.load_state_dict(state["weights"])
    agent.revisit_cost = cost
    return agent.eval()


def load_reference(reference, seed, scores, zero):
    if reference == "zero":
        return zero
    if reference == "no_rl":
        return load_rl("no_rl", seed, "fixed", scores)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        actor = SemanticPolicy(scores)
    actor.revisit_cost = 2.5
    return actor.eval()


def token(key):
    return crc32(key.encode()) % BUCKETS + 1


@lru_cache(maxsize=16384)
def pair(item, place):
    words = item.lower().split()
    ids = [token("dest " + place), token("noun " + words[-1] + " " + place)]
    ids.extend(token("word " + w + " " + place) for w in words[:3])
    return ids


@lru_cache(maxsize=4096)
def context(actions):
    return tuple(parse(a) for a in actions)


class Visible:
    """Same feature order as the memoryless models in the RL sweep."""

    def __init__(self, objects):
        self.objects = objects

    def update(self, obs, action, nxt):
        pass

    def features(self, obs):
        text = obs.text.split("You are in ")[-1]
        held = re.findall(r"^\s*an? (.+)$", obs.inventory, re.M)
        adjacent = {d.lower(): r for d, r in re.findall(r"To the (\w+) you see the ([^.\n]+)\.", text)}
        contents = re.findall(r"that (?:has|contains) ([^.]+)", text)
        actions = context(tuple(obs.actions))
        stored = {
            item
            for verb, item, _ in actions
            if verb == "take" and any(item in s and s != "nothing on it" for s in contents)
        }
        loose = sum(v == "take" and i not in stored for v, i, d in actions)
        count = len(held)
        n = self.objects
        placed = n * obs.score - 0.5 * count
        rows = []
        for v, i, d in actions:
            take, put, move, opening = v == "take", v == "put", v == "move", v == "open"
            contained = take and i in stored
            shared = put and bool(set(i.split()) & set(d.split()))
            ids = []
            if put:
                ids = pair(i, d)
            if move or opening:
                target = adjacent.get(i, "") if move else i
                ids = [token(v + " " + obj.split()[-1] + " " + target) for obj in held]
                ids.append(token(v + " " + target))
            row = [
                take,
                put,
                opening,
                v == "close",
                move,
                v == "other",
                contained,
                take and not contained,
                shared,
                count / n,
                count > 0,
                obs.score,
                placed / n,
                len(stored) / n,
                loose / n,
                len(adjacent) / 2,
                loose > 0,
                len(stored) > placed,
                count + placed == n,
                take and not contained,
                contained,
                put,
                opening,
                v == "close",
                move,
                put and ("open " + d in text),
                move and count > 0,
                opening and count > 0,
                shared,
                contained and len(stored) > placed,
                put and count == 1,
                move and loose > 0,
                move and count + placed == n,
            ]
            rows.append(row + ids + [0] * (5 - len(ids)))
        return torch.tensor(rows, dtype=torch.float32)
