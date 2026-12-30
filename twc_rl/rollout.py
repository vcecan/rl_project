from dataclasses import dataclass


@dataclass
class Step:
    prompt: str
    actions: list[str]
    chosen: int
    logp: float
    value: float | None
    reward: float
    done: bool
    truncated: bool
    features: object = None


@dataclass
class Episode:
    level: int
    seed: int
    steps: list[Step]
    success: bool
    score: float
    last_value: float | None  # V of the final state when truncated, else None


def play_episode(policy, env, seed: int) -> Episode:
    obs = env.reset(seed)
    memory = policy.new_memory()
    steps = []
    while not obs.done:
        features = memory.features(obs)
        i, logp, value = policy.act("", obs.actions, False, obs=obs, features=features)
        action = obs.actions[i]
        nxt, reward = env.step(action)
        steps.append(Step("", obs.actions, i, logp, value, reward, nxt.done, nxt.truncated, features))
        memory.update(obs, action, nxt)
        obs = nxt
    return Episode(env.level, seed, steps, obs.score >= 1.0, obs.score, 0.0)


def collect(policy, env, seeds: list[int], group_size: int = 1) -> list[Episode]:
    return [play_episode(policy, env, s) for s in seeds for _ in range(group_size)]
