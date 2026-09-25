from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout, QPushButton, QProgressBar,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView,
)


class TrainingProgressView(QWidget):
    """Display externally supplied progress and metrics, never calculate them."""

    METRIC_KEYS = ("run", "split", "class_name", "precision", "recall", "f1", "ap50")

    def __init__(self):
        super().__init__()
        self.create_widgets()
        self.build_layout()

    def create_widgets(self):
        self.status_label = QLabel("狀態：尚未連接訓練 Controller")
        self.status_label.setWordWrap(True)
        self.run_label = QLabel("訓練次數：- / -")
        self.epoch_progress = QProgressBar()
        self.epoch_progress.setRange(0, 100)
        self.epoch_progress.setValue(0)
        self.epoch_progress.setFormat("Epoch：%v / %m")
        self.start_btn = QPushButton("開始訓練")
        self.stop_btn = QPushButton("停止訓練")
        self.start_btn.setEnabled(False)
        self.start_btn.setToolTip("待 Controller 接上驗證與訓練流程後啟用。")
        self.stop_btn.setEnabled(False)
        self.metrics_table = QTableWidget(0, len(self.METRIC_KEYS))
        self.metrics_table.setHorizontalHeaderLabels([
            "訓練次序", "資料分組", "類別 / 平均", "Precision", "Recall", "F1-score", "AP@50 / mAP@50",
        ])
        self.metrics_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.output_label = QLabel("Excel：尚未產生\nYOLO 結果：尚未產生")
        self.output_label.setWordWrap(True)
        self.output_label.setTextFormat(Qt.PlainText)
        self.output_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

    def build_layout(self):
        layout = QVBoxLayout(self)
        layout.addWidget(self.status_label)
        layout.addWidget(self.run_label)
        layout.addWidget(self.epoch_progress)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.stop_btn)
        layout.addLayout(buttons)
        layout.addWidget(self.metrics_table, 1)
        layout.addWidget(self.output_label)

    def update_status(self, text):
        self.status_label.setTextFormat(Qt.PlainText)
        self.status_label.setText("狀態：" + str(text))

    def update_progress(self, run, runs, epoch, epochs):
        self.run_label.setText(f"訓練次數：{run} / {runs}")
        self.epoch_progress.setRange(0, max(1, int(epochs)))
        self.epoch_progress.setValue(max(0, min(int(epoch), max(1, int(epochs)))))

    def set_metrics(self, rows):
        self.metrics_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for column, key in enumerate(self.METRIC_KEYS):
                value = row.get(key)
                text = "-" if value is None else (f"{value:.4f}" if isinstance(value, float) else str(value))
                self.metrics_table.setItem(row_index, column, QTableWidgetItem(text))

    def set_output_paths(self, excel_path, results_dir):
        self.output_label.setText(f"Excel：{excel_path}\nYOLO 結果：{results_dir}")

    def reset(self):
        self.update_status("待機")
        self.run_label.setText("訓練次數：- / -")
        self.epoch_progress.setValue(0)
        self.metrics_table.setRowCount(0)
        self.output_label.setText("Excel：尚未產生\nYOLO 結果：尚未產生")
