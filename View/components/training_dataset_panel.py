from PyQt5.QtWidgets import (
    QGroupBox, QFormLayout, QLineEdit, QPushButton, QHBoxLayout,
    QComboBox, QSpinBox, QFileDialog,
)


class TrainingDatasetPanel(QGroupBox):
    """Dataset inputs only; scanning and splitting belong to the Model."""

    def __init__(self):
        super().__init__("資料集與拆分")
        self.create_widgets()
        self.build_layout()
        self.bind_internal_events()

    def create_widgets(self):
        self.folder_edit = QLineEdit()
        self.folder_btn = QPushButton("選擇資料夾")
        self.classes_edit = QLineEdit()
        self.classes_btn = QPushButton("選擇類別檔")
        self.classes_edit.setPlaceholderText("data.yaml 或 classes.txt")
        self.split_combo = QComboBox()
        self.split_combo.addItem("7:1:2", (7, 1, 2))
        self.split_combo.addItem("8:1:1", (8, 1, 1))
        self.runs_spin = QSpinBox()
        self.runs_spin.setRange(1, 5)

    def build_layout(self):
        layout = QFormLayout(self)
        layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder_edit)
        folder_row.addWidget(self.folder_btn)
        classes_row = QHBoxLayout()
        classes_row.addWidget(self.classes_edit)
        classes_row.addWidget(self.classes_btn)
        layout.addRow("資料集位置", folder_row)
        layout.addRow("類別名稱來源", classes_row)
        layout.addRow("Train:Valid:Test", self.split_combo)
        layout.addRow("獨立訓練次數", self.runs_spin)

    def bind_internal_events(self):
        self.folder_btn.clicked.connect(self.select_folder)
        self.classes_btn.clicked.connect(self.select_classes)

    def select_folder(self):
        path = QFileDialog.getExistingDirectory(self, "選擇含 images 與 labels 的資料夾")
        if path:
            self.folder_edit.setText(path)

    def select_classes(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇類別名稱檔", "", "類別檔 (*.yaml *.yml *.txt)"
        )
        if path:
            self.classes_edit.setText(path)

    def get_config(self):
        return {
            "dataset_dir": self.folder_edit.text().strip(),
            "classes_path": self.classes_edit.text().strip(),
            "split_ratio": self.split_combo.currentData(),
            "runs": self.runs_spin.value(),
        }

    def set_dataset_source(self, folder, classes_path=""):
        self.folder_edit.setText(str(folder))
        self.classes_edit.setText(str(classes_path))

    def set_running_state(self, is_running):
        self.setEnabled(not is_running)
