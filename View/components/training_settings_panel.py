from PyQt5.QtWidgets import (
    QGroupBox, QFormLayout, QComboBox, QSpinBox, QCheckBox,
)


class TrainingSettingsPanel(QGroupBox):
    """UI configuration, without importing torch or ultralytics."""

    def __init__(self):
        super().__init__("訓練參數")
        self.create_widgets()
        self.build_layout()
        self.bind_internal_events()

    def create_widgets(self):
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "yolo11n.pt", "yolo11l.pt", "yolo26n.pt", "yolo26l.pt",
        ])
        self.augmentation_check = QCheckBox("啟用訓練資料增強")
        self.augmentation_check.setChecked(True)
        self.augmentation_check.setToolTip("切換隨機資料增強；必要的尺寸與數值轉換仍保留。")
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 100000)
        self.epochs_spin.setValue(100)
        self.optimizer_combo = QComboBox()
        self.optimizer_combo.addItems(["auto", "SGD", "Adam", "AdamW"])
        self.patience_check = QCheckBox("啟用提早停止")
        self.patience_check.setChecked(True)
        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(1, 100000)
        self.patience_spin.setValue(50)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 4096)
        self.batch_spin.setValue(16)
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(32, 8192)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(640)
        self.device_combo = QComboBox()
        self.device_combo.addItem("自動選擇", None)
        self.device_combo.addItem("CPU", "cpu")

    def build_layout(self):
        layout = QFormLayout(self)
        layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        for label, widget in [
            ("Detection 模型", self.model_combo),
            ("資料增強", self.augmentation_check),
            ("Epochs", self.epochs_spin),
            ("優化器", self.optimizer_combo),
            ("Early stopping", self.patience_check),
            ("Patience (epochs)", self.patience_spin),
            ("Batch size", self.batch_spin),
            ("圖片大小 (px)", self.imgsz_spin),
            ("運算裝置", self.device_combo),
        ]:
            layout.addRow(label, widget)

    def bind_internal_events(self):
        self.patience_check.toggled.connect(self.patience_spin.setEnabled)

    def set_available_devices(self, devices):
        """Controller supplies detected CUDA pairs, e.g. [('CUDA 0', 0)]."""
        previous = self.device_combo.currentData()
        self.device_combo.clear()
        self.device_combo.addItem("自動選擇", None)
        self.device_combo.addItem("CPU", "cpu")
        for label, device_id in devices:
            self.device_combo.addItem(str(label), device_id)
        index = self.device_combo.findData(previous)
        self.device_combo.setCurrentIndex(max(0, index))

    def get_config(self):
        return {
            "model": self.model_combo.currentText(),
            "augmentation_enabled": self.augmentation_check.isChecked(),
            "epochs": self.epochs_spin.value(),
            "optimizer": self.optimizer_combo.currentText(),
            "patience": self.patience_spin.value() if self.patience_check.isChecked() else 0,
            "batch": self.batch_spin.value(),
            "imgsz": self.imgsz_spin.value(),
            "device": self.device_combo.currentData(),
        }

    def set_running_state(self, is_running):
        self.setEnabled(not is_running)
