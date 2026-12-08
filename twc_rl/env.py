from dataclasses import dataclass

from textworld_express import TextWorldExpressEnv

# level -> (numLocations, numItemsToPutAway); the env refuses > 4 items (spec amendment A1)
LEVELS = {1: (1, 1), 2: (1, 2), 3: (1, 3), 4: (2, 3), 5: (3, 4)}
META_ACTIONS = {"look around", "inventory"}


@dataclass
class Obs:
    text: str
    goal: str
    inventory: str
    actions: list[str]
    score: float  # normalised; success == score >= 1.0
    done: bool
    truncated: bool


class TWCEnv:
    def __init__(self, level: int, fold: str, step_limit: int = 50):
        self.fold, self.step_limit, self.steps = fold, step_limit, 0
        # our own counter enforces the limit; the env's is just a looser backstop
        self.env = TextWorldExpressEnv(envStepLimit=step_limit + 10)
        self.set_level(level)

    def set_level(self, level: int) -> None:
        locs, items = LEVELS[level]
        self.level = level
        self.env.load("twc", f"numLocations={locs},numItemsToPutAway={items},includeDoors=0,limitInventorySize=0")

    def seeds(self) -> list[int]:
        return list({"train": self.env.getValidSeedsTrain, "dev": self.env.getValidSeedsDev,
                     "test": self.env.getValidSeedsTest}[self.fold]())

    def _obs(self, infos: dict, env_done: bool) -> Obs:
        self.goal = infos["taskDescription"]
        score = infos["score"]
        truncated = self.steps >= self.step_limit and score < 1.0
        actions = sorted(infos["validActions"])
        if self.steps > 0:
            actions = [a for a in actions if a not in META_ACTIONS]
        # after turn 0, "observation" is only the action reply; "look" is the current room
        text = infos["observation"] + ("\n" + infos["look"] if self.steps > 0 else "")
        return Obs(text, self.goal, infos["inventory"], actions,
                   score, env_done or truncated, truncated)

    def reset(self, seed: int) -> Obs:
        self.steps = 0
        _, infos = self.env.reset(seed=seed, gameFold=self.fold, generateGoldPath=True)
        return self._obs(infos, False)

    def step(self, action: str) -> tuple[Obs, float]:
        self.steps += 1
        _, reward, done, infos = self.env.step(action)
        return self._obs(infos, done), reward - 0.01

    def gold(self) -> list[str]:
        return list(self.env.getGoldActionSequence())
