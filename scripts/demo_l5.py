import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re

import torch

from scripts.demo_policies import ALGORITHMS, MODES, REFERENCES, Visible, available, load_reference, load_rl
from scripts.demo_zero import ZeroShot
from twc_rl.dqn_plus import Agent as DQNAgent
from twc_rl.env import LEVELS, OBJECT_COUNTS, ROOM_COUNTS, TWCEnv
from twc_rl.memory import room
from twc_rl.semantic_memory import ROOT, read_scores


def catalogue(env, ids):
    # The item selector uses a separate pass before the agents reset.
    opposite = {"north": "south", "south": "north", "east": "west", "west": "east"}
    rooms, items = set(), {}

    def visit(obs, seen, names):
        here = room(obs)
        seen.add(here)
        rooms.add(here.capitalize())
        names.extend(a[5:] for a in obs.actions if a.startswith("take "))
        for direction, target in re.findall(r"To the (\w+) you see the ([^.\n]+)\.", obs.text):
            if target not in seen:
                nxt, _ = env.step("move " + direction.lower())
                visit(nxt, seen, names)
                env.step("move " + opposite[direction.lower()])

    for game in ids:
        items[game] = []
        visit(env.reset(game), set(), items[game])
    return rooms, items


def describe(action):
    verb, _, rest = action.partition(" ")
    if verb == "put":
        item, _, place = rest.rpartition(" in ")
        return f"Place the {item} in the {place}"
    if verb == "move":
        return f"Move {rest}"
    if verb in {"take", "open", "close"}:
        return f"{verb.capitalize()} the {rest}"
    return {"inventory": "Check inventory", "look around": "Look around"}.get(action, action)


def association_features(model, items, rooms):
    names = set(items)
    return {
        item: {
            place: [
                round(q, 4),
                None if model.transfer is None else round(model.transfer.get((item, place), 0.0), 4),
            ]
            for (obj, place), q in (model.scores or {}).items()
            if obj == item and place.capitalize() not in rooms
        }
        for item in sorted(names)
    }


def placement_weights(logits, actions):
    by_item = {}
    for i, action in enumerate(actions):
        if action.startswith("put "):
            item, _, place = action[4:].rpartition(" in ")
            by_item.setdefault(item, []).append((i, place))
    if not by_item:
        return {}
    result = {}
    for item, options in by_item.items():
        idx, places = zip(*options)
        weights = logits[list(idx)].softmax(0).tolist()
        result[item] = {place: round(p, 7) for place, p in zip(places, weights)}
    return result


class Lane:
    def __init__(self):
        self.env = TWCEnv(5, "test", generate_gold=False)

    def start(self, game, model, memory=None):
        self.model = model
        self.memory = memory if memory is not None else model.new_memory()
        self.obs = self.env.reset(game)
        self.placed = set()
        self.last = self.frame("", 0)
        return self.last

    def frame(self, action, change):
        o = self.obs
        return dict(
            room=room(o).capitalize(),
            action=action,
            label=describe(action),
            score=o.score,
            done=o.done,
            steps=self.env.steps,
            change=change,
            placed=len(self.placed),
        )

    @torch.inference_mode()
    def step(self):
        if self.obs.done:
            return self.last
        obs = self.obs
        if isinstance(self.model, ZeroShot):
            logits = self.model.logits(obs)
        else:
            features = self.memory.features(obs)
            if isinstance(self.model, DQNAgent):
                logits = self.model.action_values(features) / self.model.net.cfg.temp
            else:
                logits, _ = self.model(features)
        i = int(logits.argmax())
        preferences = placement_weights(logits, obs.actions)
        action = obs.actions[i]
        nxt, _ = self.env.step(action)
        self.memory.update(obs, action, nxt)
        delta = nxt.score - obs.score
        if action.startswith("put ") and delta > 0:
            self.placed.add(action[4:].rpartition(" in ")[0])
        elif action.startswith("take "):
            self.placed.discard(action[5:])
        self.obs = nxt
        self.last = self.frame(action, delta)
        self.last["preferences"] = preferences
        return self.last


class Race:
    def __init__(self):
        self.scores = read_scores(ROOT, "test")
        self.zero = ZeroShot()
        self.pool = ThreadPoolExecutor(max_workers=len(ALGORITHMS) + 1)
        self.lanes = [Lane() for _ in range(len(ALGORITHMS) + 1)]
        env = self.lanes[0].env
        self.games = json.loads(Path("data/games.json").read_text())
        self.layout = LEVELS[5]
        self.rooms, self.items = catalogue(env, self.games)

    def close(self):
        self.pool.shutdown()
        for lane in self.lanes:
            lane.env.close()

    def start(self, game, seed, mode, rooms, objects, reference):
        if self.layout != (rooms, objects):
            for lane in self.lanes:
                lane.env.configure(rooms, objects)
            self.layout = rooms, objects
            self.items = {}
        if game not in self.items:
            names, items = catalogue(self.lanes[0].env, [game])
            self.rooms.update(names)
            self.items.update(items)
        models = [load_rl(mode, seed, algo, self.scores) for algo in ALGORITHMS]
        reference_model = load_reference(reference, seed, self.scores, self.zero)
        frames = [
            lane.start(game, model, Visible(objects) if mode == "plain" else None)
            for lane, model in zip(self.lanes, models)
        ]
        frames.append(self.lanes[-1].start(game, reference_model))
        return frames

    def prepare(self):
        lane = self.lanes[-1]
        if lane.model is self.zero and not lane.obs.done and not self.zero.cached(lane.obs):
            return self.pool.submit(self.zero.logits, lane.obs)

    def step(self):
        return list(self.pool.map(Lane.step, self.lanes))


def main():
    from scripts.demo_qt import run

    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=1.2)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument("--reference", choices=REFERENCES, default="zero")
    parser.add_argument("--game", type=int, default=20007)
    parser.add_argument("--rooms", type=int, choices=ROOM_COUNTS, default=3)
    parser.add_argument("--objects", type=int, choices=OBJECT_COUNTS, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not available(args.mode, args.seed, args.reference):
        parser.error("Missing checkpoints for this comparison. See the demo setup in README.md.")
    race = Race()
    try:
        if args.game not in race.games:
            parser.error("Select a game from the L5 benchmark.")
        return run(race, args)
    finally:
        race.close()


if __name__ == "__main__":
    raise SystemExit(main())
