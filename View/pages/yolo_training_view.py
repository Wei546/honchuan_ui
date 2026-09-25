from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QScrollArea, QSplitter, QMessageBox,
)
from View.components.log_panel import LogPanel
from View.components.training_dataset_panel import TrainingDatasetPanel
from View.components.training_settings_panel import TrainingSettingsPanel
from View.components.training_output_panel import TrainingOutputPanel
from View.components.training_progress_view import TrainingProgressView


class YOLOTrainingView(QWidget):
    """Compose components and expose Controller-facing display methods."""

    def __init__(self):
        super().__init__()
        self._running = False
        self._controller_ready = False
        self.create_components()
        self.build_layout()
        self.bind_internal_events()

    def create_components(self):
        self.dataset_panel = TrainingDatasetPanel()
        self.settings_panel = TrainingSettingsPanel()
        self.output_panel = TrainingOutputPanel()
        self.progress_view = TrainingProgressView()
        self.log_panel = LogPanel()
        self.log_panel.log_box.setPlaceholderText("訓練流程紀錄")
        self.log_panel.log_box.setAcceptRichText(False)
        self.log_panel.log_box.document().setMaximumBlockCount(5000)

    def build_layout(self):
        root = QVBoxLayout(self)
        self.splitter = QSplitter(Qt.Horizontal)
        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        settings_layout.addWidget(self.dataset_panel)
        settings_layout.addWidget(self.settings_panel)
        settings_layout.addWidget(self.output_panel)
        settings_layout.addStretch()
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setWidget(settings)
        display = QWidget()
        display_layout = QVBoxLayout(display)
        display_layout.addWidget(self.progress_view, 3)
        display_layout.addWidget(QLabel("訓練流程紀錄"))
        display_layout.addWidget(self.log_panel, 1)
        self.splitter.addWidget(self.settings_scroll)
        self.splitter.addWidget(display)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(0, 2)
        self.splitter.setStretchFactor(1, 3)
        root.addWidget(self.splitter)

    def bind_internal_events(self):
        self.output_panel.resume_check.toggled.connect(self.update_input_state)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.splitter.setOrientation(Qt.Vertical if self.width() < 900 else Qt.Horizontal)

    def get_training_config(self):
        return {
            "dataset": self.dataset_panel.get_config(),
            "training": self.settings_panel.get_config(),
            "output": self.output_panel.get_config(),
        }

    def set_dataset_source(self, folder, classes_path=""):
        """Entry point for a future annotation Controller, not a page import."""
        if self._running or self.output_panel.resume_check.isChecked():
            raise RuntimeError("訓練或續訓模式下不可更換資料集")
        self.dataset_panel.set_dataset_source(folder, classes_path)

    def set_controller_ready(self, ready):
        self._controller_ready = bool(ready)
        self.update_input_state()

    def set_running_state(self, is_running):
        self._running = bool(is_running)
        self.update_input_state()

    def update_input_state(self):
        resume = self.output_panel.resume_check.isChecked()
        self.dataset_panel.set_running_state(self._running or resume)
        self.settings_panel.set_running_state(self._running or resume)
        self.output_panel.set_running_state(self._running)
        self.progress_view.start_btn.setEnabled(self._controller_ready and not self._running)
        self.progress_view.stop_btn.setEnabled(self._running)

    def update_status_text(self, text):
        self.progress_view.update_status(text)
        self.log_message(text)

    def log_message(self, message):
        # LogPanel.append accepts rich text; escape externally supplied paths/logs.
        from html import escape
        self.log_panel.append(escape(str(message)))

    def update_progress(self, run, runs, epoch, epochs):
        self.progress_view.update_progress(run, runs, epoch, epochs)

    def set_metrics(self, rows):
        self.progress_view.set_metrics(rows)

    def reset_training_status(self):
        self.progress_view.reset()
        self.log_panel.clear()

    def show_training_complete(self, excel_path, results_dir):
        """Call only after all runs, evaluation and Excel export succeed."""
        self.set_running_state(False)
        self.progress_view.set_output_paths(excel_path, results_dir)
        self.update_status_text("訓練與 Excel 匯出完成")
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.NoIcon)
        dialog.setWindowTitle("訓練完成")
        dialog.setTextFormat(Qt.PlainText)
        dialog.setText(f"訓練完成。\nExcel：{excel_path}\nYOLO 訓練結果：{results_dir}")
        dialog.setStandardButtons(QMessageBox.Ok)
        dialog.exec_()
