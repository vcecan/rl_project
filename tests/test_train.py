import csv
from pathlib import Path

import pytest
import torch

from conftest import FakeEnv, load_tok, make_policy
from twc_rl.train import append_csv, load_checkpoint, parse_args, save_checkpoint, train


def train_for(out, updates, algo="reinforce_baseline", env=None, curriculum="fixed"):
    env = env or FakeEnv()
    args = parse_args(["--algo", algo, "--updates", str(updates), "--seeds-per-update", "2", "--group-size", "2",
                       "--eval-every", "1000", "--curriculum", curriculum, "--out", str(out)])
    return train(args, policy=make_policy(load_tok(), value_head=algo == "ppo"), env_factory=lambda level, fold: env)


def test_resume_matches_straight_run(tmp_path):  # A9
    env_a, env_b = FakeEnv(), FakeEnv()
    a = train_for(tmp_path / "a", updates=3, env=env_a).policy
    train_for(tmp_path / "b", updates=2, env=env_b); b = train_for(tmp_path / "b", updates=3, env=env_b).policy  # resumes
    assert all(torch.equal(x, y) for x, y in zip(a.lora_state().values(), b.lora_state().values()))
    assert env_b.reset_seeds == env_a.reset_seeds  # training-seed draw continues, not restarts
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
    after = train_for(tmp_path, updates=1, algo="reinforce").policy.lora_state()
    assert before.keys() == after.keys() and any(not torch.equal(before[k], after[k]) for k in before)


def updates_in(path):
    return [int(r["update"]) for r in csv.DictReader(path.read_text().splitlines())]


def test_resume_drops_rows_logged_after_checkpoint(tmp_path):
    train_for(tmp_path, updates=2)
    append_csv(tmp_path / "log.csv", {"update": 3, "level": 1})  # crashed after logging update 3, before its checkpoint
    train_for(tmp_path, updates=3)
    assert updates_in(tmp_path / "log.csv") == [1, 2, 3]


def test_append_csv_widens_header(tmp_path):
    append_csv(tmp_path / "x.csv", {"update": 1, "loss": 0.5})
    append_csv(tmp_path / "x.csv", {"update": 2, "loss": 0.4, "value_loss": 0.1})
    assert list(csv.DictReader((tmp_path / "x.csv").read_text().splitlines())) == [
        {"update": "1", "loss": "0.5", "value_loss": ""}, {"update": "2", "loss": "0.4", "value_loss": "0.1"}]


def test_grpo_update_skips_equal_groups(tmp_path):  # every episode fails identically
    r = train_for(tmp_path, updates=1, algo="grpo", env=FakeEnv(truncate_at=1))
    assert r.last_loss == 0.0 and all(torch.isfinite(p).all() for p in r.policy.parameters())
    assert r.log_rows[-1]["skipped_groups"] == 2


def test_ppo_value_loss_logged_and_head_trains(tmp_path):
    before = [p.clone() for p in make_policy(load_tok(), value_head=True).value_parameters()]
    r = train_for(tmp_path, updates=1, algo="ppo")
    assert "value_loss" in r.log_rows[-1]
    assert any(not torch.equal(b, a) for b, a in zip(before, r.policy.value_parameters()))


def test_ucb_curriculum_visits_levels_and_resumes(tmp_path):
    r = train_for(tmp_path / "a", updates=5, curriculum="ucb")
    assert sorted(row["level"] for row in r.log_rows) == [1, 2, 3, 4, 5]
    train_for(tmp_path / "b", updates=3, curriculum="ucb")
    mid = load_checkpoint(tmp_path / "b" / "ckpt.pt")["curriculum"]
    b = train_for(tmp_path / "b", updates=5, curriculum="ucb")  # resumes mid-curriculum
    assert [row["level"] for row in b.log_rows] == [row["level"] for row in r.log_rows][3:]
    end = load_checkpoint(tmp_path / "b" / "ckpt.pt")["curriculum"]
    assert end == load_checkpoint(tmp_path / "a" / "ckpt.pt")["curriculum"] and end != mid


def test_ckpt_every_and_empty_scaler_resume(tmp_path):
    args = parse_args(["--algo", "reinforce", "--updates", "1", "--ckpt-every", "5", "--out", str(tmp_path)])
    assert args.ckpt_every == 5
    train_for(tmp_path, updates=1)
    s = load_checkpoint(tmp_path / "ckpt.pt"); s["scaler"] = {}  # as saved without CUDA
    save_checkpoint(tmp_path / "ckpt.pt", s)
    train_for(tmp_path, updates=2)  # resumes without touching the scaler
