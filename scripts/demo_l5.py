import argparse
from concurrent.futures import ThreadPoolExecutor
import re

import torch

from scripts.bench_l5 import games, policy
from scripts.train_l5 import ALGORITHMS, checkpoint
from twc_rl.dqn_plus import Agent as DQNAgent
from twc_rl.env import LEVELS, OBJECT_COUNTS, ROOM_COUNTS, TWCEnv
from twc_rl.memory import room
from twc_rl.semantic_memory import ROOT, read_scores

NAMES = ("REINFORCE", "REINFORCE + baseline", "GRPO", "PPO", "DQN")
MODES = ("full", "no_aux", "no_memory")


def available(mode, seed):
    return all(checkpoint(mode, seed, algo).is_file() for algo in ALGORITHMS)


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
            for (obj, place), q in model.scores.items()
            if obj == item and place.capitalize() not in rooms
        }
        for item in sorted(names)
    }


def placement_weights(model, features, actions):
    by_item = {}
    for i, action in enumerate(actions):
        if action.startswith("put "):
            item, _, place = action[4:].rpartition(" in ")
            by_item.setdefault(item, []).append((i, place))
    if not by_item:
        return {}
    result = {}
    with torch.inference_mode():
        if isinstance(model, DQNAgent):
            # Display relative Q-values at the training temperature. Play stays greedy.
            logits = model.action_values(features) / model.net.cfg.temp
        else:
            logits, _ = model(features)
        for item, options in by_item.items():
            idx, places = zip(*options)
            weights = logits[list(idx)].softmax(0).tolist()
            result[item] = {place: round(p, 7) for place, p in zip(places, weights)}
    return result


class Lane:
    def __init__(self):
        self.env = TWCEnv(5, "test", generate_gold=False)

    def start(self, game, model):
        self.model = model
        self.memory = model.new_memory()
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

    def step(self):
        if self.obs.done:
            return self.last
        obs = self.obs
        features = self.memory.features(obs)
        i, _, _ = self.model.act("", obs.actions, True, obs=obs, features=features)
        preferences = placement_weights(self.model, features, obs.actions)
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
        self.pool = ThreadPoolExecutor(max_workers=len(ALGORITHMS))
        self.lanes = [Lane() for _ in ALGORITHMS]
        env = self.lanes[0].env
        self.games = games(env)
        self.layout = LEVELS[5]
        self.rooms, self.items = catalogue(env, self.games)

    def close(self):
        self.pool.shutdown()
        for lane in self.lanes:
            lane.env.close()

    def start(self, game, seed, mode, rooms, objects):
        if self.layout != (rooms, objects):
            for lane in self.lanes:
                lane.env.configure(rooms, objects)
            self.layout = rooms, objects
            self.items = {}
        if game not in self.items:
            names, items = catalogue(self.lanes[0].env, [game])
            self.rooms.update(names)
            self.items.update(items)
        return [
            lane.start(game, policy(mode, seed, algo, self.scores))
            for lane, algo in zip(self.lanes, ALGORITHMS)
        ]

    def step(self):
        return list(self.pool.map(Lane.step, self.lanes))


def main():
    from scripts.demo_qt import run

    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=1.2)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument("--game", type=int, default=20007)
    parser.add_argument("--rooms", type=int, choices=ROOM_COUNTS, default=3)
    parser.add_argument("--objects", type=int, choices=OBJECT_COUNTS, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not available(args.mode, args.seed):
        parser.error(f"Missing models. Run python -m scripts.train_l5 --modes {args.mode} --seeds {args.seed}")
    race = Race()
    try:
        if args.game not in race.games:
            parser.error("Select a game from the L5 benchmark.")
        return run(race, args)
    finally:
        race.close()


if __name__ == "__main__":
    raise SystemExit(main())
