import numpy as np
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from scripts.demo_session import COLORS, TINTS, associations, chart_limit

BLUE = LinearSegmentedColormap.from_list("preferences", ["#d9ebf9", "#094883"])
INK, MUTED, GRID = "#182939", "#536575", "#dce3e9"


class Plot(FigureCanvasQTAgg):
    def __init__(self):
        super().__init__(Figure(figsize=(5, 2), facecolor="white"))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def axis(self, bounds):
        ax = self.figure.add_axes(bounds)
        ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=5)
        ax.spines[:].set_visible(False)
        return ax


class Scores(Plot):
    def refresh(self, s):
        self.figure.clear()
        ax = self.axis((0.095, 0.18, 0.86, 0.67))
        end = chart_limit(s.tick)
        ax.set(xlim=(0, end), ylim=(-2, 102), xticks=range(0, end + 1, 5), yticks=range(0, 101, 25))
        ax.set_title("Episode score (%)", loc="left", fontsize=11, color=INK)
        ax.set_title("Step", loc="right", fontsize=9, color=MUTED)
        ax.grid(color=GRID, linewidth=0.7)
        ax.axvline(s.tick, color="#8294a5", linewidth=0.8)
        for i, frame in enumerate(s.current):
            last = frame["steps"]
            ys = [row[i]["score"] * 100 for row in s.history[: last + 1]]
            selected = s.agent == i
            ax.step(
                range(last + 1),
                ys,
                where="post",
                color=COLORS[i],
                lw=2 if selected else 1.3,
                zorder=4 if selected else 3,
            )
            ax.plot(
                last,
                ys[-1],
                "o",
                color=COLORS[i],
                ms=6,
                mec="white",
                mew=0.6,
                zorder=6 if selected else 5,
                clip_on=False,
            )
        self.draw_idle()


class Preferences(Plot):
    def __init__(self, hint):
        super().__init__()
        self.hint = hint
        self.heat = None
        self.summary = ""
        self.mpl_connect("motion_notify_event", self.hover)
        self.mpl_connect("figure_leave_event", lambda _: self.hint.setText(self.summary))

    def hover(self, event):
        if event.inaxes is self.heat and event.xdata is not None and event.ydata is not None:
            row, col = round(event.ydata), round(event.xdata)
            if 0 <= row < len(self.names) and 0 <= col < len(self.weights):
                dest, options = self.names[row], self.weights[col]
                detail = (
                    f"{options[dest]:.2%} among {len(options)} valid destinations"
                    if dest in options
                    else "Unavailable"
                )
                self.hint.setText(f"Step {col+1}     {self.item} → {dest}     {detail}")
                return
        self.hint.setText(self.summary)

    def refresh(self, s):
        self.figure.clear()
        self.item = s.item
        signals = s.signals[s.agent][s.item]
        names, columns, attempts = associations(s.history, s.tick, s.agent, s.item, signals)
        self.names, self.weights = names, columns
        n, end = len(names), chart_limit(s.tick)
        self.heat = None
        if not n:
            self.summary = ""
            self.hint.clear()
            self.figure.text(.5, .5, "No placement options for this item yet.", ha="center", color=MUTED)
            self.draw_idle()
            return
        titles = []
        if signals:
            titles.append("Qwen")
            if any(values[1] is not None for values in signals.values()):
                titles.append("Classifier")
        for index, title in enumerate(titles):
            ax = self.axis((0.156 + index * 0.105, 0.055, 0.09, 0.806))
            ax.set_title(title, color=MUTED, fontsize=9, pad=9)
            ax.set(xlim=(-4.2, 9.5), ylim=(n - 0.5, -0.5), xticks=[], yticks=[])
            if not index:
                ax.set_yticks(range(n), labels=names, color=INK)
            ax.axvline(0, color="#aebbc5", lw=0.65)
            for row, name in enumerate(names):
                value = signals.get(name, [None, None])[index]
                if value is not None:
                    ax.barh(row, value, height=0.28, color="#496884" if value >= 0 else "#ac744c")
                ax.text(
                    9.3,
                    row,
                    "—" if value is None else f"{value:+.2f}",
                    ha="right",
                    va="center",
                    color=INK,
                    fontsize=9,
                )

        left = .172 + .105 * len(titles)
        ax = self.heat = self.axis((left, 0.055, .984 - left, 0.806))
        image = np.empty((n, end, 4))
        image[:] = (0.985, 0.987, 0.99, 1)
        image[:, : len(columns)] = (0.937, 0.948, 0.957, 1)
        for row, dest in enumerate(names):
            for col, options in enumerate(columns):
                if dest not in options:
                    continue
                value = options[dest]
                image[row, col] = BLUE(float(value))
                if end <= 20 and self.width() >= 1030:
                    label = (
                        "<1" if 0 < value < 0.01 else ">99" if 0.99 < value < 1 else str(round(value * 100))
                    )
                    ax.text(
                        col,
                        row,
                        label,
                        fontsize=8,
                        color="white" if value > 0.55 else INK,
                        ha="center",
                        va="center",
                    )
        ax.imshow(image, aspect="auto", interpolation="nearest")
        ax.set_yticks([])
        if not titles:
            ax.set_yticks(range(n), labels=names, color=INK)
        ticks = [1, *range(5, end + 1, 5)]
        ax.set_xticks([x - 1 for x in ticks], labels=["Step 1", *map(str, ticks[1:])])
        ax.xaxis.tick_top()
        ax.set_xticks(np.arange(0.5, end - 1), minor=True)
        ax.set_yticks(np.arange(0.5, n - 1), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=1)
        for step, (dest, correct) in attempts.items():
            if dest in names:
                ax.add_patch(
                    Rectangle(
                        (step - 1.45, names.index(dest) - 0.45),
                        0.9,
                        0.9,
                        fill=False,
                        ec="#008159" if correct else "#c13a24",
                        lw=2,
                        zorder=5,
                    )
                )
        last = next((i for i in reversed(range(len(columns))) if columns[i]), None)
        if last is None:
            self.summary = ""
        else:
            options = columns[last]
            top = max(options, key=options.get)
            self.summary = f"Step {last+1}     {s.item} → {top}     {options[top]:.1%} among {len(options)} valid destinations"
        self.hint.setText(self.summary)
        self.draw_idle()


class Charts(QWidget):
    def __init__(self, session):
        super().__init__()
        self.s = session
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.scores = Scores()
        top.addWidget(self.scores, 47)
        table = self.table = QTableWidget(len(session.names), 5)
        table.setHorizontalHeaderLabels(["Policy / last action", "Room", "Placed", "Steps", "Score"])
        table.verticalHeader().hide()
        table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        table.setShowGrid(False)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.cellClicked.connect(self.pick_agent)
        table.setMinimumHeight(32 + len(session.names) * (2 * table.fontMetrics().height() + 6))
        top.addWidget(table, 53)
        layout.addLayout(top, 47)
        controls = QHBoxLayout()
        self.agents, self.objects = QComboBox(), QComboBox()
        self.objects.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.objects.setMinimumContentsLength(21)
        self.agents.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.agents.currentIndexChanged.connect(self.pick_agent)
        self.objects.currentTextChanged.connect(self.pick_item)
        for title, combo in (("Policy", self.agents), ("Item", self.objects)):
            controls.addWidget(QLabel(title))
            controls.addWidget(combo)
        controls.addStretch()
        controls.addWidget(
            QLabel(
                "Darker blue = higher weight (%)    ·    Grey = unavailable    ·    Green = correct    ·    Red = wrong"
            )
        )
        layout.addLayout(controls)
        self.hint = QLabel()
        self.matrix = Preferences(self.hint)
        layout.addWidget(self.matrix, 53)
        layout.addWidget(self.hint)
        self.reset_items()

    def reset_items(self):
        with QSignalBlocker(self.agents):
            self.agents.clear()
            self.agents.addItems(self.s.names)
            self.agents.setCurrentIndex(self.s.agent)
        with QSignalBlocker(self.objects):
            self.objects.clear()
            self.objects.addItems(self.s.items)
            self.objects.setCurrentText(self.s.item)

    def pick_agent(self, index, column=0):
        self.s.agent = index
        with QSignalBlocker(self.agents):
            self.agents.setCurrentIndex(index)
        self.refresh()

    def pick_item(self, item):
        self.s.item = item
        self.matrix.refresh(self.s)

    def refresh(self):
        s = self.s
        for i, f in enumerate(s.current):
            effect = (
                "Solved"
                if f["score"] == 1
                else "Step limit" if f["done"] else (f'{f["change"]*100:+g} pts' if f["change"] else "")
            )
            values = [
                s.names[i] + "\n" + (f["label"] or "Ready"),
                f["room"],
                f'{f["placed"]}/{s.objects}',
                str(f["steps"]),
                f'{100*f["score"]:g}%' + ("\n" + effect if effect else ""),
            ]
            for j, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setToolTip(value)
                cell.setTextAlignment(Qt.AlignVCenter | (Qt.AlignLeft if not j else Qt.AlignCenter))
                cell.setForeground(QColor(COLORS[i] if j in (0, 4) else INK))
                cell.setBackground(QColor(TINTS[i] if s.agent == i else "#f5f7f9" if i % 2 else "white"))
                self.table.setItem(i, j, cell)
        self.scores.refresh(s)
        self.matrix.refresh(s)
