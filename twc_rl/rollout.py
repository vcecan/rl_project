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
    obs, history, steps = env.reset(seed), [], []
    while not obs.done:
        prompt = build_prompt(tok, obs, history)
        i, logp, value = policy.act(prompt, obs.actions, greedy, obs=obs)
        action = obs.actions[i]
        nxt, reward = env.step(action)
        steps.append(Step(prompt, obs.actions, i, logp, value, reward, nxt.done, nxt.truncated))
        history.append((action, nxt.text))
        obs = nxt
    last_value = None
    if obs.truncated:
        last_value = policy.act(build_prompt(tok, obs, history), obs.actions, greedy, obs=obs)[2]
    return Episode(env.level, seed, steps, obs.score >= 1.0, obs.score, last_value)


def collect(policy, env, seeds: list[int], group_size: int = 1) -> list[Episode]:
    return [play_episode(policy, env, s) for s in seeds for _ in range(group_size)]
