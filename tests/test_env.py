import pytest
from conftest import HAS_JAVA

from twc_rl.env import META_ACTIONS, TWCEnv

pytestmark = pytest.mark.skipif(not HAS_JAVA, reason="needs Java")


def test_reset_returns_sorted_actions_and_goal():
    obs = TWCEnv(1, "train").reset(seed=TWCEnv(1, "train").seeds()[0])
    assert obs.actions == sorted(obs.actions) and obs.goal and not obs.done


def test_gold_path_solves_l1():
    env = TWCEnv(1, "train"); obs = env.reset(env.seeds()[0])
    total = 0.0
    for a in env.gold():
        obs, r = env.step(a); total += r
    assert obs.done and not obs.truncated and obs.score >= 1.0
    assert abs(total - (1.0 - 0.01 * len(env.gold()))) < 1e-6


def test_meta_actions_filtered_after_first_turn():
    env = TWCEnv(1, "train"); obs = env.reset(env.seeds()[0])
    obs, _ = env.step(obs.actions[0])
    assert not META_ACTIONS & set(obs.actions)


def test_step_limit_sets_truncated():
    env = TWCEnv(1, "train", step_limit=3); obs = env.reset(env.seeds()[0])
    for _ in range(3):
        obs, _ = env.step("inventory" if "inventory" in obs.actions else obs.actions[0])
    assert obs.done and (obs.truncated or obs.score >= 1.0)


def test_folds_have_disjoint_seeds():
    tr, dv = set(TWCEnv(1, "train").seeds()), set(TWCEnv(1, "dev").seeds())
    assert tr and dv and not tr & dv


def test_game_params_pin_doors_and_inventory():
    p = TWCEnv(3, "train").env.gameParams
    assert "includeDoors=0" in p and "limitInventorySize=0" in p


def test_obs_after_step_still_describes_room():
    env = TWCEnv(1, "train"); obs = env.reset(env.seeds()[0])
    obs, _ = env.step(next(a for a in obs.actions if a.startswith("take ")))
    assert obs.text.startswith("You take") and "In one part of the room you see" in obs.text


def test_starts_when_jvm_logs_to_stdout(monkeypatch):
    # Colab's JVM prints a cgroup warning to stdout, which py4j misreads as the port number
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", "-Xlog:gc=info:stdout")
    env = TWCEnv(1, "train")
    assert env.reset(env.seeds()[0]).actions
