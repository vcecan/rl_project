"""Day-one env check: per level, seed counts, then 10 random episodes (action-count and speed stats)."""
import random
import time

from twc_rl.env import LEVELS, TWCEnv

for level in LEVELS:
    try:
        env = TWCEnv(level, "train")
    except Exception as e:
        print(f"L{level} {LEVELS[level]}: REFUSED: {e}")
        continue
    counts = {f: len(TWCEnv(level, f).seeds()) for f in ("train", "dev", "test")}
    rng, sizes, secs = random.Random(0), [], []
    for seed in env.seeds()[:10]:
        t0 = time.time()
        obs = env.reset(seed)
        sizes.append(len(obs.actions))
        while not obs.done:
            obs, _ = env.step(rng.choice(obs.actions))
            sizes.append(len(obs.actions))
        secs.append(time.time() - t0)
    print(f"L{level} {LEVELS[level]}: seeds {counts}, actions mean {sum(sizes)/len(sizes):.1f} "
          f"max {max(sizes)}, {sum(secs)/len(secs):.2f}s/episode")
