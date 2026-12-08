import pytest
from transformers import AutoTokenizer

from twc_rl.env import Obs
from twc_rl.prompt import build_prompt


@pytest.fixture(scope="session")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


def make_obs(**overrides):
    fields = dict(text="obs", goal="goal", inventory="Inventory: \n  Your inventory is currently empty.\n",
                  actions=["look around"], score=0.0, done=False, truncated=False)
    return Obs(**{**fields, **overrides})


def test_prompt_contains_parts_and_last_three_history(tok):
    hist = [(f"a{i}", f"r{i}") for i in range(5)]
    p = build_prompt(tok, make_obs(text="You see a sock.", goal="Tidy up."), hist)
    assert "You see a sock." in p and "Tidy up." in p and "a4" in p and "a2" in p and "a1" not in p


def test_long_observation_fits_cap_and_keeps_goal(tok):
    p = build_prompt(tok, make_obs(text="word " * 2000, goal="Tidy up."), [("a", "r")] * 3)
    assert len(tok(p).input_ids) <= 400 and "Tidy up." in p and p.rstrip().endswith("assistant")


def test_no_tokenizer_returns_plain_text():
    p = build_prompt(None, make_obs(text="You see a sock.", goal="Tidy up."), [("a1", "r1")])
    assert "Tidy up." in p and "You see a sock." in p and "a1" in p and "<|im_start|>" not in p
