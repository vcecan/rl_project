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

from scripts.demo_l5 import MODES, NAMES, available
from scripts.demo_session import Comparison, MODE_NAMES, SPEEDS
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
        "Five agents play separate copies of the same game. The first to put every object "
        "in its correct place within 50 steps wins. Agents can tie."
    )
    intro.setWordWrap(True)
    layout.addWidget(intro)
    form = QFormLayout()
    for title, description in (
        (
            "Playback",
            "Choose a game and click Start. Pause and use Back, Next or the slider to inspect steps.",
        ),
        ("Layout", "Choose 1–3 rooms and 1–4 objects. Changing either restarts all five agents."),
        ("Training", "All models trained with 3 rooms and 4 objects. Other layouts use the same weights."),
        (
            "Scoring",
            "Objects have equal value. Holding one earns half its value and correct placement earns the rest.",
        ),
        (
            "Preferences",
            "Select a policy and an item. Hover over the blue cells to compare valid placements before each action.",
        ),
        (
            "Model inputs",
            "Qwen and the classifier score item–destination pairs. Each agent takes its highest-scoring action.",
        ),
        ("DQN weights", "The chart converts Q-values into relative weights using softmax at training temperature."),
    ):
        form.addRow(title, QLabel(description))
    layout.addLayout(form)
    layout.addWidget(QLabel("<b>How the policies were trained</b>"))
    methods = QFormLayout()
    for name, description in zip(
        NAMES,
        (
            "Weights actions by the discounted rewards that followed them.",
            "Subtracts a running average return to reduce variation in updates.",
            "Compares returns across attempts at the same game.",
            "Uses a value estimate and clipping to discourage large policy changes.",
            "Double Dueling DQN estimates action values from replayed experience and three-step returns.",
        ),
    ):
        methods.addRow(name, QLabel(description))
    layout.addLayout(methods)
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
        head.addStretch()
        self.game, self.seed, self.mode, self.speed = (QComboBox() for _ in range(4))
        self.rooms, self.objects = QComboBox(), QComboBox()
        for title, combo, options, index in (
            ("Game", self.game, list(map(str, session.choices)), session.choices.index(session.game)),
            ("Rooms", self.rooms, list(map(str, ROOM_COUNTS)), ROOM_COUNTS.index(session.rooms)),
            ("Objects", self.objects, list(map(str, OBJECT_COUNTS)), OBJECT_COUNTS.index(session.objects)),
            ("Seed", self.seed, ["0", "1", "2"], session.seed),
            ("Model", self.mode, [MODE_NAMES[m] for m in MODES], MODES.index(session.mode)),
            ("Speed", self.speed, [f"{v:g}×" for v in SPEEDS], session.speed),
        ):
            head.addWidget(QLabel(title))
            combo.addItems(options)
            combo.setCurrentIndex(index)
            combo.setMaxVisibleItems(16)
            head.addWidget(combo)
            head.addSpacing(9)
        for combo in (self.game, self.rooms, self.objects, self.seed, self.mode):
            combo.currentIndexChanged.connect(self.reset)
        self.speed.currentIndexChanged.connect(self.set_speed)
        self.help = QPushButton("Guide")
        self.help.clicked.connect(self.open_guide)
        head.addWidget(self.help)
        layout.addLayout(head)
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
        try:
            self.s.advance()
        except (Py4JError, OSError) as exc:
            self.pause()
            QMessageBox.critical(self, "Simulation stopped", str(exc))
            return
        self.refresh()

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
        if not available(MODES[self.mode.currentIndex()], self.seed.currentIndex()):
            with QSignalBlocker(self.mode), QSignalBlocker(self.seed):
                self.mode.setCurrentIndex(MODES.index(s.mode))
                self.seed.setCurrentIndex(s.seed)
            QMessageBox.information(self, "Models unavailable", "Run python -m scripts.train_l5 for all models.")
            return
        s.game = int(self.game.currentText())
        s.rooms = int(self.rooms.currentText())
        s.objects = int(self.objects.currentText())
        s.seed = self.seed.currentIndex()
        s.mode = MODES[self.mode.currentIndex()]
        s.restart()
        self.charts.reset_items()
        self.refresh()

    def update_controls(self):
        s = self.s
        if not s.running:
            self.timer.stop()
        self.play.setText("Pause" if s.running else "Replay" if s.done else "Resume" if s.tick else "Start")
        self.back.setEnabled(s.tick > 0)
        self.next.setEnabled(not s.done)
        self.step.setText(f"Step {s.tick:02} / 50")
        with QSignalBlocker(self.slider):
            self.slider.setValue(s.tick)
        solved = [(f["steps"], NAMES[i]) for i, f in enumerate(s.current) if f["score"] == 1]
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
    session = Comparison(race, args.game, args.seed, args.mode, args.delay, args.rooms, args.objects)
    window = Window(session)
    window.showMaximized()
    return app.exec()
