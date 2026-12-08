"""Curriculum bandits over difficulty levels, driven by absolute learning progress (ALP)."""
import math
import random
import statistics

K, THRESHOLD = 32, 0.7  # ALP window; schedule advances at this mean success


class Curriculum:
    def __init__(self, name, levels, seed, fixed_level=3):
        self.name, self.levels, self.fixed_level = name, sorted(levels), fixed_level
        self.rng = random.Random(seed)
        self.hist = {l: [] for l in self.levels}  # episode successes per level
        self.pulls = {l: 0 for l in self.levels}
        init = [0.0, 0.0] if name == "ucb" else [1.0, 1.0]  # ucb: [ALP reward sum, unused]; thompson: Beta(a, b)
        self.stat = {l: list(init) for l in self.levels}

    def alp(self, level) -> float:
        h = self.hist[level]
        return abs(statistics.fmean(h[-K:]) - statistics.fmean(h[-2 * K:-K])) if len(h) >= 2 * K else 0.0

    def choose(self) -> int:
        if self.name == "fixed":
            return self.fixed_level
        if self.name == "uniform":
            return self.rng.choice(self.levels)
        if self.name == "schedule":  # lowest level whose last-K mean is below threshold (or lacks K episodes)
            return next((l for l in self.levels[:-1] if len(self.hist[l]) < K or statistics.fmean(self.hist[l][-K:]) < THRESHOLD),
                        self.levels[-1])
        if self.name == "thompson":
            return max(self.levels, key=lambda l: self.rng.betavariate(*self.stat[l]))
        untried = [l for l in self.levels if not self.pulls[l]]
        if untried:
            return untried[0]
        n = sum(self.pulls.values())
        return max(self.levels, key=lambda l: self.stat[l][0] / self.pulls[l] + math.sqrt(2) * math.sqrt(math.log(n) / self.pulls[l]))

    def update(self, level, successes) -> None:
        self.hist[level] += [bool(s) for s in successes]
        self.pulls[level] += 1
        a = self.alp(level)
        if self.name == "ucb":
            self.stat[level][0] += a
        elif self.name == "thompson":
            self.stat[level][0] += a; self.stat[level][1] += 1 - a

    def state_dict(self) -> dict:
        return {"hist": {l: list(h) for l, h in self.hist.items()}, "pulls": dict(self.pulls),
                "stat": {l: list(v) for l, v in self.stat.items()}, "rng": self.rng.getstate()}

    def load_state_dict(self, d) -> None:
        self.hist, self.pulls, self.stat = d["hist"], d["pulls"], d["stat"]
        self.rng.setstate(d["rng"])


def make_curriculum(name: str, levels: list[int], seed: int, fixed_level: int = 3) -> Curriculum:
    assert name in ("fixed", "uniform", "schedule", "ucb", "thompson"), name
    return Curriculum(name, levels, seed, fixed_level)
