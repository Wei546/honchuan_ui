from PyQt5.QtWidgets import (
    QGroupBox, QFormLayout, QLineEdit, QPushButton, QHBoxLayout,
    QCheckBox, QFileDialog,
)


class TrainingOutputPanel(QGroupBox):
    """Project, result destination and resume source, without file writes."""

    def __init__(self):
        super().__init__("儲存與續訓")
        self.create_widgets()
        self.build_layout()
        self.bind_internal_events()
        self.update_resume_state()

    def create_widgets(self):
        self.project_edit = QLineEdit()
        self.project_btn = QPushButton("選擇位置")
        self.results_edit = QLineEdit()
        self.results_btn = QPushButton("選擇位置")
        self.resume_check = QCheckBox("從 checkpoint 繼續訓練")
        self.checkpoint_edit = QLineEdit()
        self.checkpoint_btn = QPushButton("選擇 checkpoint")

    def build_layout(self):
        layout = QFormLayout(self)
        layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        for label, edit, button in [
            ("Project 位置", self.project_edit, self.project_btn),
            ("訓練結果位置", self.results_edit, self.results_btn),
        ]:
            row = QHBoxLayout()
            row.addWidget(edit)
            row.addWidget(button)
            layout.addRow(label, row)
        layout.addRow(self.resume_check)
        row = QHBoxLayout()
        row.addWidget(self.checkpoint_edit)
        row.addWidget(self.checkpoint_btn)
        layout.addRow("Checkpoint", row)

    def bind_internal_events(self):
        self.project_btn.clicked.connect(self.select_project)
        self.results_btn.clicked.connect(self.select_results)
        self.checkpoint_btn.clicked.connect(self.select_checkpoint)
        self.resume_check.toggled.connect(self.update_resume_state)

    def select_project(self):
        path = QFileDialog.getExistingDirectory(self, "選擇 Project 儲存位置")
        if path:
            self.project_edit.setText(path)

    def select_results(self):
        path = QFileDialog.getExistingDirectory(self, "選擇訓練結果儲存位置")
        if path:
            self.results_edit.setText(path)

    def select_checkpoint(self):
        path, _ = QFileDialog.getOpenFileName(self, "選擇續訓 checkpoint", "", "Checkpoint (*.pt)")
        if path:
            self.checkpoint_edit.setText(path)

    def update_resume_state(self):
        resume = self.resume_check.isChecked()
        self.checkpoint_edit.setEnabled(resume)
        self.checkpoint_btn.setEnabled(resume)
        for widget in (self.project_edit, self.project_btn, self.results_edit, self.results_btn):
            widget.setEnabled(not resume)

    def get_config(self):
        resume = self.resume_check.isChecked()
        return {
            "project_dir": self.project_edit.text().strip(),
            "results_dir": self.results_edit.text().strip(),
            "save": True,
            "resume": resume,
            "checkpoint_path": self.checkpoint_edit.text().strip() if resume else "",
        }

    def set_running_state(self, is_running):
        self.setEnabled(not is_running)
