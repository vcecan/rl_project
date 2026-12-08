import shutil

import pytest

from conftest import FakeEnv, FakeEnvFactory, FakePolicy
from twc_rl.baselines import GoldAgent, RandomAgent
from twc_rl.evaluate import evaluate, load_eval_seeds


def test_evaluate_metrics_on_fake_env():
    r = evaluate(FakePolicy(index_of="take sock"), FakeEnvFactory(), level=1, fold="dev", seeds=[1, 2])
    assert r == {"success_rate": 1.0, "mean_steps_solved": 2.0, "mean_score": 1.0, "repeated_actions_per_episode": 1.0}  # "take sock" twice = 1 repeat


def test_evaluate_unsolved_episode():
    r = evaluate(FakePolicy(), lambda lv, fd: FakeEnv(truncate_at=1), level=1, fold="dev", seeds=[1])
    assert r == {"success_rate": 0.0, "mean_steps_solved": 0.0, "mean_score": 0.5, "repeated_actions_per_episode": 0.0}


def test_frozen_seeds_shape():
    s = load_eval_seeds()
    assert set(s) == {"dev", "test"} and all(len(v) == 200 for f in s.values() for v in f.values())
    assert set(s["dev"]) == {1, 2, 3, 4, 5}


def test_random_agent_valid_and_reproducible():
    a, b = RandomAgent(0), RandomAgent(0)
    xs = [a.act("p", ["a", "b", "c"], True)[0] for _ in range(20)]
    assert xs == [b.act("p", ["a", "b", "c"], True)[0] for _ in range(20)]
    assert all(0 <= x < 3 for x in xs)


def test_gold_agent_solves_real_l1():
    if shutil.which("java") is None:
        pytest.skip("no java")
    from twc_rl.env import TWCEnv
    env = TWCEnv(1, "dev")
    r = evaluate(GoldAgent(env), lambda level, fold: env, 1, "dev", env.seeds()[:2])
    assert r["success_rate"] == 1.0
