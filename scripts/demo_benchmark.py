import csv

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from scripts.demo_policies import NAMES



def table(columns, rows):
    view = QTableWidget(len(rows), len(columns) + 1)
    view.setHorizontalHeaderLabels(["Policy", *columns])
    view.verticalHeader().hide()
    view.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    view.setEditTriggers(QAbstractItemView.NoEditTriggers)
    view.setSelectionMode(QAbstractItemView.NoSelection)
    view.setAlternatingRowColors(True)
    view.setShowGrid(False)
    for i, name in enumerate(rows):
        view.setItem(i, 0, QTableWidgetItem(name))
    view.setMinimumHeight(view.horizontalHeader().sizeHint().height() + len(rows) * 26 + 2)
    view.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
    return view


class Benchmark(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Benchmark")
        with open("data/demo_benchmark.csv", newline="") as f:
            self.data = {(r["agent"], r["mode"]): r for r in csv.DictReader(f)}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(9)
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Success rate</b>"))
        self.budget = QComboBox()
        self.budget.addItem("Within 50 steps", "wins50")
        self.budget.addItem("Within 20 steps", "wins20")
        head.addWidget(self.budget)
        head.addStretch()
        head.addWidget(QLabel("200 games   ·   3 rooms   ·   4 objects"))
        layout.addLayout(head)
        self.zero = QLabel()
        layout.addWidget(self.zero)
        layout.addWidget(QLabel("<b>RL without a language model</b>"))
        self.classic = table(["RL only", "RL + memory"], NAMES)
        layout.addWidget(self.classic, 4)
        layout.addWidget(
            QLabel("These policies were tuned separately and use different observation features.")
        )
        layout.addSpacing(4)
        layout.addWidget(QLabel("<b>Component comparison</b>"))
        self.components = table(["Memory + priors", "Add Qwen", "Add classifier"], [*NAMES, "Fixed policy"])
        layout.addWidget(self.components, 5)
        for text in (
            "Each column retains the previous inputs. Training settings stay fixed within each RL row.",
            "The fixed policy uses no RL updates. The dash marks an untested configuration.",
            "Greedy actions, three seeds per policy. Qwen zero-shot runs once per game. Hover for counts.",
        ):
            layout.addWidget(QLabel(text))
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.budget.currentIndexChanged.connect(self.refresh)
        self.resize(810, 634)
        self.refresh()

    def refresh(self):
        key = self.budget.currentData()

        def value(name, mode):
            entry = self.data[name, mode]
            wins, n = int(entry[key]), int(entry["episodes"])
            return f"{wins / n:.2%}", f"{wins} / {n} episodes"

        pct, counts = value("Qwen zero-shot", "zero")
        self.zero.setText(f"Qwen2.5-0.5B zero-shot     {pct}     ({counts})")
        for view, modes in (
            (self.classic, ["plain", "memory"]),
            (self.components, ["memory_prior", "memory_prior_qwen", "full"]),
        ):
            for row in range(view.rowCount()):
                name = view.item(row, 0).text()
                keys = [None, "initial", "no_rl"] if name == "Fixed policy" else modes
                for col, mode in enumerate(keys, 1):
                    pct, counts = value(name, mode) if mode else ("—", "Not evaluated")
                    cell = QTableWidgetItem(pct)
                    cell.setTextAlignment(Qt.AlignCenter)
                    cell.setToolTip(counts)
                    view.setItem(row, col, cell)
