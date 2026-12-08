from twc_rl.env import Obs


class FakeEnv:
    """Game of n_steps steps: actions act1..actN (n_steps > 2) or ["go east", "take sock"]; last step needs the right one."""

    def __init__(self, n_steps: int = 2, truncate_at: int | None = None):
        self.n_steps, self.level, self.steps, self.truncate_at = n_steps, 1, 0, truncate_at

    def _obs(self, text: str, score: float = 0.0, done: bool = False) -> Obs:
        if self.n_steps == 2:
            actions = ["go east", "take sock"]
        else:
            actions = [f"act{self.steps + 1}", "noop"]
        return Obs(text, "goal", "", actions, score, done, False)

    def reset(self, seed: int) -> Obs:
        self.steps = 0
        return self._obs("start")

    def step(self, action: str):
        self.steps += 1
        if self.truncate_at is not None and self.steps >= self.truncate_at:
            return Obs(f"after {action}", "goal", "", ["noop"], 0.5, True, True), 0.0
        done = self.steps >= self.n_steps
        return self._obs(f"after {action}", 1.0 if done else 0.0, done), 0.0


class FakePolicy:
    def __init__(self, index_of: str = "take sock", value: float | None = None):
        self.index_of, self.value = index_of, value

    def act(self, prompt, actions, greedy, obs=None):
        return (actions.index(self.index_of) if self.index_of in actions else 0), 0.0, self.value


class FakeEnvFactory:
    def __call__(self, level: int, fold: str) -> FakeEnv:
        return FakeEnv()
