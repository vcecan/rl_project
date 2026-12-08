import pytest
import torch

from twc_rl.algos import clipped_pg_loss, discounted_returns, gae, grpo_advantages, reinforce_advantages
from twc_rl.rollout import Episode, Step


def ep(rewards, values=None, truncated=False, last_value=None):
    values = values or [None] * len(rewards)
    n = len(rewards)
    steps = [Step("p", ["a"], 0, 0.0, v, r, i == n - 1 and not truncated, i == n - 1 and truncated)
             for i, (r, v) in enumerate(zip(rewards, values))]
    return Episode(1, 0, steps, False, sum(rewards), last_value)


def ep_with_return(R, n_steps):
    return ep([0.0] * (n_steps - 1) + [R])


def test_discounted_returns():
    assert discounted_returns([0, 0, 1], 0.5) == pytest.approx([0.25, 0.5, 1.0])


def test_reinforce_baseline():
    assert reinforce_advantages(ep([0, 1]), 0.5, 0.25) == pytest.approx([0.25, 0.75])


def test_grpo_normalizes_and_broadcasts():
    adv = grpo_advantages([ep_with_return(1.0, n_steps=2), ep_with_return(0.0, n_steps=3)])
    assert adv[0] == pytest.approx([1.0, 1.0], abs=1e-4) and adv[1] == pytest.approx([-1.0] * 3, abs=1e-4)


def test_grpo_equal_returns_skipped():
    assert grpo_advantages([ep_with_return(-0.5, 2)] * 8) is None


def test_gae_terminal_vs_truncated():
    term, targets = gae(ep([0, 1], [0.5, 0.5], False, None), 1.0, 1.0)
    trunc = gae(ep([0, 1], [0.5, 0.5], True, 2.0), 1.0, 1.0)[0]
    assert term == pytest.approx([0.5, 0.5]) and trunc == pytest.approx([2.5, 2.5])
    assert targets == pytest.approx([1.0, 1.0])


def test_clipped_loss_equals_reinforce_at_ratio_one():
    lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss = clipped_pg_loss(lp, lp.detach(), torch.tensor([1.0, -1.0]))
    loss.backward()
    assert lp.grad.tolist() == pytest.approx([-0.5, 0.5])


def test_clipped_loss_clips():
    new, old, adv = torch.tensor([0.0]), torch.tensor([-1.0]), torch.tensor([1.0])
    assert clipped_pg_loss(new, old, adv).item() == pytest.approx(-1.2)
