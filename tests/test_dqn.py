import zlib

import torch
from conftest import FakeEnvFactory

from twc_rl.dqn import DQNAgent, bow, train_dqn
from twc_rl.env import Obs
from twc_rl.evaluate import evaluate


def test_bow_is_stable_across_processes():
    assert bow("take sock")[zlib.crc32(b"sock") % 2048] == 1


def test_dqn_learns_fake_env():  # "take sock" always wins
    agent = train_dqn(FakeEnvFactory(), steps=2000, seed=0)
    assert evaluate(agent, FakeEnvFactory(), 1, "dev", [1, 2, 3])["success_rate"] == 1.0


def test_dqn_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    agent = DQNAgent()
    obs = Obs("a room", "goal", "", ["take sock", "go east"], 0.0, False, False)
    agent.save(tmp_path / "q.pt")
    assert torch.equal(agent.q_values(obs), DQNAgent.load(tmp_path / "q.pt").q_values(obs))
