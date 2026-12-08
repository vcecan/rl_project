import functools
import subprocess

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from twc_rl.env import Obs
from twc_rl.policy import LLMPolicy


def _has_java() -> bool:  # shutil.which finds the macOS /usr/bin/java stub even without a JRE
    try:
        return subprocess.run(["java", "-version"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


HAS_JAVA = _has_java()


@functools.cache
def load_tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


@pytest.fixture
def tok():
    return load_tok()


def make_policy(tok, value_head=False):
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, intermediate_size=128))
    return LLMPolicy("unused", value_head=value_head, model=model, tokenizer=tok)


class FakeEnv:
    """Game of n_steps steps: actions act1..actN (n_steps > 2) or ["go east", "take sock"]; last step needs the right one."""

    def __init__(self, n_steps: int = 2, truncate_at: int | None = None):
        self.n_steps, self.level, self.steps, self.truncate_at = n_steps, 1, 0, truncate_at
        self.reset_seeds = []

    def _obs(self, text: str, score: float = 0.0, done: bool = False) -> Obs:
        if self.n_steps == 2:
            actions = ["go east", "take sock"]
        else:
            actions = [f"act{self.steps + 1}", "noop"]
        return Obs(text, "goal", "", actions, score, done, False)

    def seeds(self) -> list[int]:
        return list(range(10))

    def reset(self, seed: int) -> Obs:
        self.steps = 0
        self.reset_seeds.append(seed)
        return self._obs("start")

    def step(self, action: str):
        self.steps += 1
        if self.truncate_at is not None and self.steps >= self.truncate_at:
            return Obs(f"after {action}", "goal", "", ["noop"], 0.5, True, True), 0.0
        done = self.steps >= self.n_steps
        return self._obs(f"after {action}", 1.0 if done else 0.0, done), (1.0 if done else 0.0)


class FakePolicy:
    def __init__(self, index_of: str = "take sock", value: float | None = None):
        self.index_of, self.value = index_of, value

    def act(self, prompt, actions, greedy, obs=None):
        return (actions.index(self.index_of) if self.index_of in actions else 0), 0.0, self.value


class FakeEnvFactory:
    def __call__(self, level: int, fold: str) -> FakeEnv:
        return FakeEnv()
