import os
import sys

from PySide6.QtCore import Qt, QTimer, QSignalBlocker
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from matplotlib import rcParams
from py4j.protocol import Py4JError

from scripts.demo_policies import MODES, REFERENCES, available
from scripts.demo_benchmark import Benchmark
from scripts.demo_session import Comparison, SPEEDS
from scripts.demo_qt_charts import Charts
from twc_rl.env import OBJECT_COUNTS, ROOM_COUNTS

TITLE = "Demo RL"


def guide(parent):
    dialog = QDialog(parent)
    dialog.setWindowTitle("Guide")
    layout = QVBoxLayout(dialog)
    layout.setSpacing(14)
    layout.addWidget(QLabel("<b>TextWorld Commonsense</b>"))
    intro = QLabel(
        "Four RL agents and one reference play separate copies of the same game. "
        "The first to put every object away correctly within 50 steps wins. Ties are possible."
    )
    intro.setWordWrap(True)
    layout.addWidget(intro)
    form = QFormLayout()
    for title, description in (
        ("Playback", "Choose a setup and reference, then press Start. Pause to inspect any recorded step."),
        (
            "Layout",
            "Changing the game, rooms or objects restarts all agents. Training used 3 rooms and 4 objects.",
        ),
        ("Score", "Picking up an object earns half its value. Correct placement earns the rest."),
        (
            "Preferences",
            "Select an agent and item. Each blue column compares valid destinations at that step.",
        ),
        ("RL only", "Uses the current observation, inventory, valid commands and score."),
        ("Memory", "Tracks visited rooms, previous attempts and their effects. It resets after each game."),
        ("Priors", "Initial action preferences and penalties for unproductive repetitions."),
        (
            "RL + Qwen",
            "Adds frozen Qwen placement scores to memory and priors. The full model also learns a classifier.",
        ),
        (
            "Qwen zero-shot",
            "Qwen2.5-0.5B ranks commands directly using the observation and up to three recent exchanges.",
        ),
        (
            "Fixed policy",
            "Combines memory, priors and Qwen with an optional trained classifier. No RL updates.",
        ),
        ("REINFORCE", "Weights actions by the discounted rewards that followed them."),
        ("GRPO", "Compares returns across attempts at the same game."),
        ("PPO", "Uses a value estimate and limits the size of policy updates."),
        (
            "DQN",
            "Double Dueling DQN estimates action values. Its chart uses softmax at training temperature.",
        ),
    ):
        label = QLabel(description)
        label.setWordWrap(True)
        form.addRow(title, label)
    layout.addLayout(form)
    dialog.resize(805, 540)
    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.exec()
    dialog.deleteLater()


class Window(QMainWindow):
    def __init__(self, session):
        super().__init__()
        self.s = session
        self.setWindowTitle(TITLE)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.advance)
        widget = QWidget()
        self.setCentralWidget(widget)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        head = QHBoxLayout()
        heading = QLabel(TITLE)
        font = heading.font()
        font.setPointSizeF(font.pointSizeF() + 3)
        heading.setFont(font)
        head.addWidget(heading)
        head.addSpacing(20)
        self.mode, self.reference = QComboBox(), QComboBox()
        for title, combo, options, current in (
            ("RL setup", self.mode, MODES, session.mode),
            ("Reference", self.reference, REFERENCES, session.reference),
        ):
            head.addWidget(QLabel(title))
            for key, label in options.items():
                combo.addItem(label, key)
            combo.setCurrentIndex(combo.findData(current))
            head.addWidget(combo)
            head.addSpacing(10)
        head.addStretch()
        self.benchmark = QPushButton("Benchmark")
        self.benchmark.clicked.connect(self.open_benchmark)
        head.addWidget(self.benchmark)
        self.help = QPushButton("Guide")
        self.help.clicked.connect(self.open_guide)
        head.addWidget(self.help)
        layout.addLayout(head)

        settings = QHBoxLayout()
        self.game, self.seed, self.speed = (QComboBox() for _ in range(3))
        self.rooms, self.objects = QComboBox(), QComboBox()
        for title, combo, options, index in (
            ("Game", self.game, list(map(str, session.choices)), session.choices.index(session.game)),
            ("Rooms", self.rooms, list(map(str, ROOM_COUNTS)), ROOM_COUNTS.index(session.rooms)),
            ("Objects", self.objects, list(map(str, OBJECT_COUNTS)), OBJECT_COUNTS.index(session.objects)),
            ("Seed", self.seed, ["0", "1", "2"], session.seed),
            ("Speed", self.speed, [f"{v:g}×" for v in SPEEDS], session.speed),
        ):
            settings.addWidget(QLabel(title))
            combo.addItems(options)
            combo.setCurrentIndex(index)
            combo.setMaxVisibleItems(16)
            settings.addWidget(combo)
            settings.addSpacing(9)
        settings.addStretch()
        self.description = QLabel()
        settings.addWidget(self.description)
        layout.addLayout(settings)
        self.pending = None
        self.selectors = (self.game, self.rooms, self.objects, self.seed, self.mode, self.reference)
        for combo in self.selectors:
            combo.currentIndexChanged.connect(self.reset)
        self.speed.currentIndexChanged.connect(self.set_speed)
        self.charts = Charts(session)
        layout.addWidget(self.charts, 1)
        bottom = QHBoxLayout()
        self.play, self.back, self.next, self.reset_button = (
            QPushButton(t) for t in ("Start", "Back", "Next", "Reset")
        )
        for button, callback in (
            (self.play, self.toggle),
            (self.back, self.go_back),
            (self.next, self.go_next),
            (self.reset_button, self.reset),
        ):
            button.clicked.connect(callback)
            bottom.addWidget(button)
        self.play.setDefault(True)
        bottom.addSpacing(14)
        self.step = QLabel()
        bottom.addWidget(self.step)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 50)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self.seek)
        bottom.addWidget(self.slider, 1)
        self.result = QLabel()
        bottom.addWidget(self.result)
        layout.addLayout(bottom)
        self.set_speed(session.speed)
        self.resize(1380, 810)
        self.refresh()

    def set_speed(self, index):
        self.s.speed = index
        self.timer.setInterval(round(self.s.interval * 1000))

    def pause(self):
        self.s.running = False
        self.timer.stop()
        self.update_controls()

    def open_guide(self):
        self.pause()
        guide(self)

    def open_benchmark(self):
        self.pause()
        dialog = Benchmark(self)
        dialog.exec()
        dialog.deleteLater()

    def toggle(self):
        if self.s.running:
            self.pause()
            return
        if self.s.done:
            self.reset()
        self.s.running = True
        self.timer.start()
        self.advance()

    def advance(self):
        if self.pending is not None:
            return
        if self.s.tick == self.s.farthest and not self.s.done:
            self.pending = self.s.race.prepare()
            if self.pending is not None:
                self.timer.stop()
                for control in (
                    *self.selectors,
                    self.back,
                    self.next,
                    self.slider,
                    self.reset_button,
                    self.play,
                ):
                    control.setEnabled(False)
                self.result.setText("Scoring actions with Qwen…")
                QTimer.singleShot(60, self.finish_scoring)
                return
        try:
            self.s.advance()
        except (Py4JError, OSError) as exc:
            self.pause()
            QMessageBox.critical(self, "Simulation stopped", str(exc))
            return
        self.refresh()

    def finish_scoring(self):
        if not self.pending.done():
            QTimer.singleShot(60, self.finish_scoring)
            return
        future, self.pending = self.pending, None
        for control in (*self.selectors, self.slider, self.reset_button, self.play):
            control.setEnabled(True)
        if future.exception() is not None:
            self.pause()
            QMessageBox.warning(self, "Qwen unavailable", str(future.exception()))
            return
        self.advance()
        if self.s.running:
            self.timer.start()

    def go_next(self):
        self.pause()
        self.advance()

    def go_back(self):
        self.seek(self.s.tick - 1)

    def seek(self, tick):
        self.pause()
        self.s.tick = max(0, min(self.s.farthest, tick))
        self.refresh()

    def reset(self):
        self.pause()
        s = self.s
        mode, reference = self.mode.currentData(), self.reference.currentData()
        if not available(mode, self.seed.currentIndex(), reference):
            for combo, old in zip(self.selectors, (s.game, s.rooms, s.objects, s.seed, s.mode, s.reference)):
                with QSignalBlocker(combo):
                    if combo in (self.mode, self.reference):
                        combo.setCurrentIndex(combo.findData(old))
                    else:
                        combo.setCurrentText(str(old))
            QMessageBox.information(
                self,
                "Models unavailable",
                "Missing checkpoints for this comparison. See the demo setup in README.md.",
            )
            return
        s.game = int(self.game.currentText())
        s.rooms = int(self.rooms.currentText())
        s.objects = int(self.objects.currentText())
        s.seed = self.seed.currentIndex()
        s.mode, s.reference = mode, reference
        s.restart()
        self.charts.reset_items()
        self.refresh()

    def update_controls(self):
        s = self.s
        self.description.setText(
            {
                "plain": "Current observation only",
                "memory": "Episode history · No LLM",
                "priors": "Episode history · Action priors · No LLM",
                "no_aux": "Memory · Priors · Qwen 0.5B",
                "full": "Memory · Priors · Qwen 0.5B · Classifier",
                "no_memory": "Qwen 0.5B · Classifier · No episode memory",
            }[s.mode]
        )
        if self.pending is not None:
            return
        if not s.running:
            self.timer.stop()
        self.play.setText("Pause" if s.running else "Replay" if s.done else "Resume" if s.tick else "Start")
        self.back.setEnabled(s.tick > 0)
        self.next.setEnabled(not s.done)
        self.step.setText(f"Step {s.tick:02} / 50")
        with QSignalBlocker(self.slider):
            self.slider.setValue(s.tick)
        solved = [(f["steps"], s.names[i]) for i, f in enumerate(s.current) if f["score"] == 1]
        if solved:
            best = min(t for t, _ in solved)
            names = [name for t, name in solved if t == best]
            winners = "All five agents" if len(names) == len(s.current) else " / ".join(names)
            self.result.setText(
                ("First · " if len(names) == 1 else "Tie · ")
                + winners
                + f"    {best} steps    {len(solved)}/{len(s.current)} solved"
            )
        else:
            self.result.setText("Step limit reached" if s.done else "")

    def refresh(self):
        self.update_controls()
        self.charts.refresh()

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


def application():
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(TITLE)
    if hasattr(app.styleHints(), "setColorScheme"):
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    if not QFontDatabase.families() and sys.platform == "win32":
        for style in ("segoeui", "segoeuib"):
            QFontDatabase.addApplicationFont(os.path.join(os.environ["WINDIR"], "Fonts", style + ".ttf"))
    family = "Segoe UI" if "Segoe UI" in QFontDatabase.families() else app.font().family()
    app.setFont(QFont(family, 10))
    rcParams["font.family"] = [family, "DejaVu Sans"]
    return app


def run(race, args):
    app = application()
    session = Comparison(
        race, args.game, args.seed, args.mode, args.delay, args.rooms, args.objects, args.reference
    )
    window = Window(session)
    window.showMaximized()
    return app.exec()
