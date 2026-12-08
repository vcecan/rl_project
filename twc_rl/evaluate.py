import json
from pathlib import Path

from twc_rl.rollout import play_episode

SEEDS_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_seeds.json"


def load_eval_seeds() -> dict[str, dict[int, list[int]]]:
    raw = json.loads(SEEDS_PATH.read_text())
    return {fold: {int(lv): s for lv, s in levels.items()} for fold, levels in raw.items()}


def evaluate(agent, env_factory, level: int, fold: str, seeds: list[int]) -> dict:
    env = env_factory(level, fold)
    eps = [play_episode(agent, env, s, greedy=True) for s in seeds]
    solved = [len(e.steps) for e in eps if e.success]
    repeats = []
    for e in eps:
        chosen = [s.actions[s.chosen] for s in e.steps]
        repeats.append(sum(a in chosen[:i] for i, a in enumerate(chosen)))
    return {
        "success_rate": len(solved) / len(eps),
        "mean_steps_solved": sum(solved) / len(solved) if solved else 0.0,
        "mean_score": sum(e.score for e in eps) / len(eps),
        "repeated_actions_per_episode": sum(repeats) / len(eps),
    }
