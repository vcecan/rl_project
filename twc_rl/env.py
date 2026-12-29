import os
from dataclasses import dataclass

from textworld_express import TextWorldExpressEnv

# py4j reads the JVM's first stdout line as its port; route JVM logging (e.g. Colab's cgroup warning) to stderr
_JVM_LOG_TO_STDERR = "-Xlog:disable -Xlog:all=warning:stderr"

# Level number to (rooms, objects).
LEVELS = {1: (1, 1), 2: (1, 2), 3: (1, 3), 4: (2, 3), 5: (3, 4)}
ROOM_COUNTS = range(1, 4)
OBJECT_COUNTS = range(1, 5)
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
    def __init__(self, level: int, fold: str, step_limit: int = 50, *, generate_gold: bool = True):
        self.fold, self.step_limit, self.steps = fold, step_limit, 0
        self.generate_gold = generate_gold
        opts = os.environ.get("JAVA_TOOL_OPTIONS", "")
        if _JVM_LOG_TO_STDERR not in opts:
            os.environ["JAVA_TOOL_OPTIONS"] = f"{opts} {_JVM_LOG_TO_STDERR}".strip()
        # our own counter enforces the limit; the env's is just a looser backstop
        self.env = TextWorldExpressEnv(envStepLimit=step_limit + 10)
        self.set_level(level)

    def set_level(self, level: int) -> None:
        self.configure(*LEVELS[level])

    def configure(self, rooms: int, objects: int) -> None:
        self.env.load("twc", f"numLocations={rooms},numItemsToPutAway={objects},includeDoors=0,limitInventorySize=0")
        self.level = next((k for k, size in LEVELS.items() if size == (rooms, objects)), None)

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
        _, infos = self.env.reset(seed=seed, gameFold=self.fold, generateGoldPath=self.generate_gold)
        return self._obs(infos, False)

    def step(self, action: str) -> tuple[Obs, float]:
        self.steps += 1
        _, reward, done, infos = self.env.step(action)
        return self._obs(infos, done), reward - 0.01

    def gold(self) -> list[str]:
        return list(self.env.getGoldActionSequence())

    def close(self):
        self.env.close()
        # TextWorld's destructor can send another shutdown request while Java is exiting.
        self.env._gateway.java_process.wait(timeout=10)
