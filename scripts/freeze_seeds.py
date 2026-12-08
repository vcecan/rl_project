"""Freeze 200 eval seeds per (fold, level) into data/eval_seeds.json."""
import json
import random

from twc_rl.env import LEVELS, TWCEnv

out = {}
for fold in ("dev", "test"):
    out[fold] = {}
    for level in LEVELS:
        seeds = TWCEnv(level, fold).seeds()
        random.Random(0).shuffle(seeds)
        out[fold][str(level)] = seeds[:200]
json.dump(out, open("data/eval_seeds.json", "w"))
