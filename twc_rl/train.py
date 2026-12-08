"""Main RL training loop: collect episodes, compute advantages, one clipped-PG update, log, checkpoint, resume."""
import argparse
import csv
import functools
import os
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from twc_rl.algos import clipped_pg_loss, gae, grpo_advantages, reinforce_advantages
from twc_rl.curriculum import make_curriculum
from twc_rl.evaluate import evaluate, load_eval_seeds
from twc_rl.env import LEVELS
from twc_rl.rollout import collect

GAMMA, ENT_COEF, LORA_LR, VALUE_LR, MAX_GRAD_NORM, BASELINE_MOMENTUM = 0.99, 0.01, 1e-5, 1e-4, 1.0, 0.9
VALUE_COEF = 0.5


@dataclass
class TrainResult:
    policy: object
    log_rows: list[dict]
    last_loss: float


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["reinforce", "reinforce_baseline", "grpo", "ppo"], required=True)
    p.add_argument("--curriculum", choices=["fixed", "uniform", "schedule", "ucb", "thompson"], default="fixed")
    p.add_argument("--level", type=int, default=3)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--seeds-per-update", type=int, default=2)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=None)  # default: 1 for reinforce*, 2 for grpo/ppo
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out", required=True)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=100)
    return p.parse_args(argv)


def save_checkpoint(path, state: dict) -> None:
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)  # our own file; holds Python RNG tuples


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))  # union of keys, first-seen order
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields, restval="")
        w.writeheader()
        w.writerows(rows)


def append_csv(path: Path, row: dict) -> None:
    if not path.exists():
        return write_csv(path, [row])
    with open(path, newline="") as f:
        fields = next(csv.reader(f))
    if not set(row) <= set(fields):
        return write_csv(path, read_csv(path) + [row])  # new column: rewrite with the union header
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fields, restval="").writerow(row)


def rng_state(seed_rng: random.Random) -> dict:
    s = {"python": random.getstate(), "seed_rng": seed_rng.getstate(), "numpy": np.random.get_state(),
         "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        s["mps"] = torch.mps.get_rng_state()
    return s


def set_rng_state(s: dict, seed_rng: random.Random) -> None:
    random.setstate(s["python"]); seed_rng.setstate(s["seed_rng"]); np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    if "mps" in s and torch.backends.mps.is_available():
        torch.mps.set_rng_state(s["mps"])


def train(args, policy=None, env_factory=None) -> TrainResult:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    seed_rng = random.Random(args.seed)
    if policy is None:
        from twc_rl.policy import LLMPolicy
        policy = LLMPolicy(args.model, value_head=args.algo == "ppo")
    if env_factory is None:
        from twc_rl.env import TWCEnv
        env_factory = functools.cache(TWCEnv)  # one JVM per (level, fold)
    groups = [{"params": policy.lora_parameters(), "lr": LORA_LR}, {"params": policy.value_parameters(), "lr": VALUE_LR}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]])
    cuda = policy.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    epochs = args.epochs or (2 if args.algo in ("grpo", "ppo") else 1)
    update, baseline = 0, None
    cur = make_curriculum(args.curriculum, sorted(LEVELS), args.seed, args.level)

    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        s = load_checkpoint(ckpt)
        policy.load_lora_state(s["lora_state"]); opt.load_state_dict(s["optimizer"])
        if s["scaler"]:  # empty when saved on MPS/CPU
            scaler.load_state_dict(s["scaler"])
        update, baseline = s["update"], s["baseline"]
        cur.load_state_dict(s["curriculum"])
        set_rng_state(s["rng"], seed_rng)
    for path in (out / "log.csv", out / "eval.csv"):  # drop rows logged after the last checkpoint; they are redone
        if path.exists():
            kept = [r for r in read_csv(path) if int(r["update"]) <= update]
            if kept:
                write_csv(path, kept)
            else:
                path.unlink()

    def checkpoint():
        save_checkpoint(ckpt, {"lora_state": policy.lora_state(), "optimizer": opt.state_dict(),
                               "scaler": scaler.state_dict(), "update": update, "baseline": baseline,
                               "curriculum": cur.state_dict(), "rng": rng_state(seed_rng)})

    rows, loss_total = [], float("nan")
    dev_seeds = None
    while update < args.updates:
        update += 1
        t0 = time.time()
        level = cur.choose()
        env = env_factory(level, "train")
        eps = collect(policy, env, seed_rng.sample(env.seeds(), args.seeds_per_update), args.group_size)

        cur.update(level, [e.success for e in eps])
        returns = [sum(s.reward for s in e.steps) for e in eps]
        skipped, targets = 0, [None] * len(eps)
        if args.algo == "reinforce":
            advs = [reinforce_advantages(e, GAMMA, 0.0) for e in eps]
        elif args.algo == "grpo":  # consecutive group_size episodes share a seed
            advs = []
            for i in range(0, len(eps), args.group_size):
                a = grpo_advantages(eps[i:i + args.group_size])
                skipped += a is None
                advs += a or [[]] * len(eps[i:i + args.group_size])  # skipped group: no steps
        elif args.algo == "ppo":
            advs, targets = zip(*(gae(e, GAMMA, 0.95) for e in eps))
            flat = [a for adv in advs for a in adv]
            mu, sd = statistics.fmean(flat), statistics.pstdev(flat)
            advs = [[(a - mu) / (sd + 1e-8) for a in adv] for adv in advs]
        else:
            if baseline is None:
                baseline = statistics.fmean(returns)
            advs = [reinforce_advantages(e, GAMMA, baseline) for e in eps]
            baseline = BASELINE_MOMENTUM * baseline + (1 - BASELINE_MOMENTUM) * statistics.fmean(returns)

        batch = [(s, a, t) for e, adv, tgt in zip(eps, advs, targets)
                 for s, a, t in zip(e.steps, adv, tgt or [None] * len(adv))]
        loss_total, ent_total, vloss_total = 0.0, 0.0, 0.0  # stay 0.0 when every group is skipped (no step taken)
        for _ in range(epochs if batch else 0):
            loss_total, ent_total, vloss_total = 0.0, 0.0, 0.0
            opt.zero_grad()
            for step, adv, tgt in batch:  # one step at a time so memory stays flat
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    d, v = policy.dist(step.prompt, step.actions)
                idx = torch.tensor(step.chosen, device=policy.device)
                ent = d.entropy()
                loss = clipped_pg_loss(d.log_prob(idx), torch.tensor(step.logp, device=policy.device),
                                       torch.tensor(adv, device=policy.device)) - ENT_COEF * ent
                if tgt is not None:
                    vloss = (v - torch.tensor(tgt, device=policy.device)) ** 2
                    loss = loss + VALUE_COEF * vloss
                    vloss_total += vloss.item() / len(batch)
                loss = loss / len(batch)
                scaler.scale(loss).backward()
                loss_total += loss.item(); ent_total += ent.item() / len(batch)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(policy.lora_parameters() + policy.value_parameters(), MAX_GRAD_NORM)
            scaler.step(opt)
            scaler.update()

        row = {"update": update, "level": level, "success_rate": statistics.fmean(e.success for e in eps),
               "mean_return": statistics.fmean(returns), "loss": loss_total, "entropy": ent_total,
               "seconds": time.time() - t0}
        if args.algo == "grpo":
            row["skipped_groups"] = skipped
        if args.algo == "ppo":
            row["value_loss"] = vloss_total
        rows.append(row)
        append_csv(out / "log.csv", row)
        print(row, flush=True)

        if update % args.eval_every == 0:
            dev_seeds = dev_seeds or load_eval_seeds()["dev"]
            r = evaluate(policy, env_factory, level, "dev", dev_seeds[level][:50])
            append_csv(out / "eval.csv", {"update": update, "level": level, **r})
        if update % args.ckpt_every == 0:
            checkpoint()
    checkpoint()
    return TrainResult(policy, rows, loss_total)
