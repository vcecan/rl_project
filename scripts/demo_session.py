from scripts.demo_l5 import association_features
from scripts.demo_policies import NAMES, REFERENCES

COLORS = ("#215BB2", "#A45112", "#7942A2", "#00775E", "#BC3251")
TINTS = ("#E0EDFF", "#FBEBD6", "#F1E7FC", "#D8F3EB", "#FBE0E6")
SPEEDS = (0.5, 1, 2, 4)


def chart_limit(tick):
    return min(50, max(20, ((tick + 9) // 10) * 10))


def associations(history, tick, lane, item, signals, limit=8):
    columns, tried, peak = [], {}, {}
    for step in range(1, min(tick, history[tick][lane]["steps"]) + 1):
        frame = history[step][lane]
        candidates = frame.get("preferences", {}).get(item, {})
        columns.append(candidates)
        for dest, weight in candidates.items():
            peak[dest] = max(weight, peak.get(dest, 0.0))
        if frame["action"].startswith("put " + item + " in "):
            dest = frame["action"].rpartition(" in ")[2]
            tried[step] = dest, frame["change"] > 0
    recent = {dest: t for t, (dest, _) in tried.items()}
    ranked = sorted(
        set(signals) | set(peak),
        key=lambda d: (-recent.get(d, 0), -peak.get(d, -1), -signals.get(d, [0])[0], d),
    )
    first = {}
    for i, col in enumerate(columns):
        for d in col:
            first.setdefault(d, i)
    chosen = ranked[:limit]
    chosen.sort(key=lambda d: (first.get(d, 100), -signals.get(d, [0])[0], d))
    return chosen, columns, tried


class Comparison:
    def __init__(
        self, race, game=20007, seed=0, mode="full", delay=1.2, rooms=3, objects=4, reference="zero"
    ):
        self.race = race
        self.agent = NAMES.index("PPO")
        self.reference = reference
        self.item = None
        self.choices = race.games
        self.rooms, self.objects = rooms, objects
        self.game, self.seed, self.mode = game, seed, mode
        self.delay = max(0.08, delay)
        self.speed = 1
        self.restart()

    def restart(self):
        self.running = False
        self.tick = self.farthest = 0
        self.names = (*NAMES, REFERENCES[self.reference])
        self.history = [
            self.race.start(self.game, self.seed, self.mode, self.rooms, self.objects, self.reference)
        ]
        self.items = self.race.items[self.game]
        if self.item not in self.items:
            self.item = "shampoo" if "shampoo" in self.items else self.items[0]
        self.signals = [
            association_features(lane.model, self.items, self.race.rooms) for lane in self.race.lanes
        ]

    @property
    def current(self):
        return self.history[self.tick]

    @property
    def done(self):
        return all(f["done"] for f in self.current)

    @property
    def interval(self):
        return self.delay / SPEEDS[self.speed]

    def advance(self):
        if self.done:
            self.running = False
            return
        if self.tick == self.farthest:
            self.history.append(self.race.step())
        self.tick += 1
        self.farthest = max(self.tick, self.farthest)
        if self.done:
            self.running = False
