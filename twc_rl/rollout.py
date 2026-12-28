from dataclasses import dataclass

from twc_rl.prompt import build_prompt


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


def play_episode(policy, env, seed: int, greedy: bool = False) -> Episode:
    tok = getattr(policy, "tokenizer", None)
    memory = policy.new_memory() if hasattr(policy, "new_memory") else None
    obs, history, steps = env.reset(seed), [], []
    while not obs.done:
        prompt = build_prompt(tok, obs, history)
        features = memory.features(obs) if memory is not None else None
        if memory is None:
            i, logp, value = policy.act(prompt, obs.actions, greedy, obs=obs)
        else:
            i, logp, value = policy.act(prompt, obs.actions, greedy, obs=obs, features=features)
        action = obs.actions[i]
        nxt, reward = env.step(action)
        steps.append(Step(prompt, obs.actions, i, logp, value, reward, nxt.done, nxt.truncated, features))
        if memory is not None:
            memory.update(obs, action, nxt)
        history.append((action, nxt.text))
        obs = nxt
    last_value = None
    if obs.truncated and memory is not None:
        # L5 treats the action limit as the end of the task.
        last_value = 0.0
    elif obs.truncated:
        last_value = policy.act(build_prompt(tok, obs, history), obs.actions, greedy, obs=obs)[2]
    return Episode(env.level, seed, steps, obs.score >= 1.0, obs.score, last_value)


def collect(policy, env, seeds: list[int], group_size: int = 1) -> list[Episode]:
    return [play_episode(policy, env, s) for s in seeds for _ in range(group_size)]
