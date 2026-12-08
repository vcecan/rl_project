import math
import random


class RandomAgent:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act(self, prompt, actions, greedy, obs=None):
        return self.rng.randrange(len(actions)), math.log(1 / len(actions)), None


class GoldAgent:
    """Plays the gold path; the path is fixed per episode so it is fetched once at step 0."""

    def __init__(self, env):
        self.env, self.path = env, []

    def act(self, prompt, actions, greedy, obs=None):
        if self.env.steps == 0:
            self.path = self.env.gold()
        return actions.index(self.path[self.env.steps]), 0.0, None
