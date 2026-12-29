import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.bench_l5 import games
from scripts.demo_l5 import catalogue
from twc_rl.env import OBJECT_COUNTS, ROOM_COUNTS, TWCEnv
from twc_rl.memory import parse, room
from twc_rl.semantic_memory import MODEL, ROOT


class DestinationPrior:
    def __init__(self, model_name):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.cache = {}

    @torch.inference_mode()
    def score(self, pairs):
        inputs, rows, cols, ids = [], [], [], []
        for i, (item, destination) in enumerate(pairs):
            prompt = f"When tidying a house, the best place to put the {item} is in the"
            prefix = self.tokenizer.encode(prompt, add_special_tokens=False)
            suffix = self.tokenizer.encode(" " + destination, add_special_tokens=False)
            inputs.append(torch.tensor(prefix + suffix))
            rows.extend([i] * len(suffix))
            cols.extend(range(len(prefix) - 1, len(prefix) + len(suffix) - 1))
            ids.extend(suffix)
        x = pad_sequence(inputs, batch_first=True).to(self.device)
        h = self.model.model(input_ids=x, use_cache=False).last_hidden_state
        logits = self.model.lm_head(h[rows, cols])
        logp = logits.float().log_softmax(-1)[range(len(ids)), ids].cpu()
        sums = torch.zeros(len(inputs)).index_add_(0, torch.tensor(rows), logp)
        self.cache.update(zip(pairs, sums.tolist()))


def vocabulary(fold):
    # Collect names from public observations without using rewards or solutions.
    env = TWCEnv(5, fold, generate_gold=False)
    items, places = {"object"}, set()
    rng = random.Random(64)
    for seed in env.seeds():
        obs = env.reset(seed)
        seen = set()
        held = False
        while not obs.done:
            here = room(obs)
            takes = []
            moves = []
            for action in obs.actions:
                verb, item, dest = parse(action)
                if verb == "take":
                    items.add(item)
                    takes.append(action)
                if verb == "move":
                    moves.append(action)
                if verb == "open":
                    places.add(item)
                if verb == "put":
                    places.add(dest)
            places.add(here)
            if held:
                seen.add(here)
            if len(seen) == 3:
                break
            if takes and not held:
                action = takes[0]
                held = True
            else:
                action = rng.choice(moves)
            obs, _ = env.step(action)
    if fold == "test":
        # A game ID can yield different objects when the layout changes.
        ids = games(env)
        for rooms in ROOM_COUNTS:
            for count in OBJECT_COUNTS:
                env.configure(rooms, count)
                _, objects = catalogue(env, ids)
                for names in objects.values():
                    items.update(names)
    env.close()
    return items, places


@torch.inference_mode()
def embed(fold, prior, root):
    data = json.loads((root / f"{fold}.json").read_text())
    items = sorted({i for i, _, _ in data["scores"]})
    vectors = []
    for j in range(0, len(items), 16):
        names = items[j : j + 16]
        inputs = [
            torch.tensor(prior.tokenizer.encode("The " + name, add_special_tokens=False)) for name in names
        ]
        x = pad_sequence(inputs, batch_first=True).to(prior.device)
        states = prior.model.model(input_ids=x, use_cache=False, output_hidden_states=True).hidden_states
        for i, tokens in enumerate(inputs):
            vectors.append(
                torch.cat([states[k][i, 1 : len(tokens)].float().mean(0) for k in (8, 16, 22)]).cpu()
            )
    torch.save(dict(model=MODEL, fold=fold, items=items, vectors=torch.stack(vectors)), root / f"{fold}.pt")


def build(fold, prior, root):
    items, places = vocabulary(fold)
    pairs = [(i, p) for i in sorted(items) for p in sorted(places)]
    missing = [k for k in pairs if k not in prior.cache]
    print(fold, len(items), len(places), len(missing), prior.device, flush=True)
    for j in range(0, len(missing), 24):
        prior.score(missing[j : j + 24])
        if j % 1200 == 0:
            print(fold, j, flush=True)
    rows = [[i, p, prior.cache[i, p]] for i, p in pairs]
    out = root / f"{fold}.json"
    out.write_text(json.dumps(dict(model=MODEL, fold=fold, scores=rows), allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folds", nargs="+", choices=["train", "dev", "test"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    prior = DestinationPrior(MODEL)
    for fold in args.folds:
        build(fold, prior, args.root)
        embed(fold, prior, args.root)


if __name__ == "__main__":
    main()
