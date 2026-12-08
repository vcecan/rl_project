import torch

from conftest import FakeEnv, FakePolicy
from twc_rl.rollout import collect, play_episode


def test_episode_records_steps_and_success():
    ep = play_episode(FakePolicy(index_of="take sock"), FakeEnv(), seed=7)
    assert ep.success and len(ep.steps) == 2 and ep.steps[-1].done and ep.steps[0].actions == ["go east", "take sock"]


def test_group_plays_same_seed():
    eps = collect(FakePolicy(index_of="take sock"), FakeEnv(), seeds=[3, 4], group_size=8)
    assert [e.seed for e in eps] == [3] * 8 + [4] * 8


def test_history_passed_to_prompt_is_last_three():
    ep = play_episode(FakePolicy(), FakeEnv(n_steps=6), seed=0)
    p = ep.steps[4].prompt  # 5th step: history is steps 2-4
    assert all(f"> act{i}\n" in p for i in (2, 3, 4)) and "> act1\n" not in p


def test_truncated_episode_records_last_value():
    ep = play_episode(FakePolicy(value=0.7), FakeEnv(n_steps=6, truncate_at=2), seed=0)
    assert ep.steps[-1].truncated and not ep.success and ep.last_value == 0.7


def test_rollout_logp_matches_recomputed():
    from conftest import load_tok, make_policy
    policy = make_policy(load_tok())
    ep = play_episode(policy, FakeEnv(n_steps=3), seed=0)
    for s in ep.steps:
        lp = policy.dist(s.prompt, s.actions)[0].log_prob(torch.tensor(s.chosen))
        assert torch.allclose(lp, torch.tensor(s.logp), atol=1e-5)
