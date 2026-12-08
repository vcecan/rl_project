import pytest

from twc_rl.curriculum import make_curriculum

LV = [1, 2, 3, 4, 5]


def test_fixed_always_l3(): assert {make_curriculum("fixed", LV, 0).choose() for _ in range(20)} == {3}

def test_schedule_advances_at_threshold():
    c = make_curriculum("schedule", LV, 0); c.update(1, [True] * 32); assert c.choose() == 2

def test_alp_sees_forgetting():
    c = make_curriculum("ucb", LV, 0); c.update(2, [True] * 32 + [False] * 32)
    assert c.alp(2) == pytest.approx(1.0)

def test_ucb_tries_each_arm_first():
    c = make_curriculum("ucb", LV, 0); seen = []
    for _ in range(5): l = c.choose(); seen.append(l); c.update(l, [False] * 16)
    assert sorted(seen) == LV

def test_state_roundtrip():
    c = make_curriculum("thompson", LV, 0); c.update(1, [True] * 70)
    d = make_curriculum("thompson", LV, 0); d.load_state_dict(c.state_dict()); assert d.state_dict() == c.state_dict()
