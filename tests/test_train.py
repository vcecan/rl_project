from pathlib import Path

import pytest
import torch

from conftest import FakeEnv, load_tok, make_policy
from twc_rl.train import load_checkpoint, parse_args, save_checkpoint, train


def train_for(out, updates, algo="reinforce_baseline", env=FakeEnv()):
    args = parse_args(["--algo", algo, "--updates", str(updates), "--seeds-per-update", "2", "--group-size", "2",
                       "--eval-every", "1000", "--out", str(out)])
    return train(args, policy=make_policy(load_tok()), env_factory=lambda level, fold: env).policy


def test_resume_matches_straight_run(tmp_path):  # A9
    a = train_for(tmp_path / "a", updates=3)
    train_for(tmp_path / "b", updates=2); b = train_for(tmp_path / "b", updates=3)  # second call resumes
    assert all(torch.equal(x, y) for x, y in zip(a.lora_state().values(), b.lora_state().values()))
    assert len((tmp_path / "b" / "log.csv").read_text().splitlines()) == 1 + 3  # one header, log continued


def boom(obj, path, *a, **k):
    Path(path).write_bytes(b"partial")
    raise RuntimeError("disk full")


def test_crash_mid_save_keeps_previous(tmp_path, monkeypatch):  # Review Focus 4
    save_checkpoint(tmp_path / "ckpt.pt", {"update": 1})
    monkeypatch.setattr(torch, "save", boom)  # raises after creating the tmp file
    with pytest.raises(RuntimeError): save_checkpoint(tmp_path / "ckpt.pt", {"update": 2})
    assert load_checkpoint(tmp_path / "ckpt.pt")["update"] == 1


def test_reinforce_update_changes_lora(tmp_path):
    before = make_policy(load_tok()).lora_state()
    after = train_for(tmp_path, updates=1, algo="reinforce").lora_state()
    assert before.keys() == after.keys() and any(not torch.equal(before[k], after[k]) for k in before)
