from PyQt5.QtWidgets import (
    QGroupBox,
    QLabel,
    QPushButton,
    QGridLayout,
    QDoubleSpinBox,
    QLineEdit,
    QFileDialog
)


class YOLOPanel(QGroupBox):
    """
    YOLO 即時推論控制面板。

    職責：
    1. 選擇 YOLO 權重
    2. 設定 confidence threshold
    3. 提供開始 / 停止檢測按鈕

    不負責：
    1. 載入 YOLO model
    2. 執行 YOLO 推論
    3. 影像處理
    """

    def __init__(self):
        super().__init__("YOLO 即時推論檢測")

        self.create_widgets()
        self.build_layout()
        self.bind_internal_events()

    def create_widgets(self):
        self.weight_path_edit = QLineEdit()
        self.weight_path_edit.setPlaceholderText("請選擇 YOLO 權重檔案，例如 best.pt")
        self.weight_path_edit.setReadOnly(True)

        self.browse_weight_btn = QPushButton("瀏覽權重")

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.0001, 0.95)
        self.conf_spin.setDecimals(4)
        self.conf_spin.setSingleStep(0.0005)
        self.conf_spin.setValue(0.0500)

        self.start_btn = QPushButton("開始檢測")
        self.stop_btn = QPushButton("停止檢測")
        self.stop_btn.setEnabled(False)

    def build_layout(self):
        grid = QGridLayout()

        row = 0
        grid.addWidget(QLabel("YOLO 權重檔案"), row, 0)
        grid.addWidget(self.weight_path_edit, row, 1)

        row += 1
        grid.addWidget(self.browse_weight_btn, row, 0, 1, 2)

        row += 1
        grid.addWidget(QLabel("YOLO 信心閾值"), row, 0)
        grid.addWidget(self.conf_spin, row, 1)

        row += 1
        grid.addWidget(self.start_btn, row, 0)
        grid.addWidget(self.stop_btn, row, 1)

        self.setLayout(grid)

    def bind_internal_events(self):
        self.browse_weight_btn.clicked.connect(self.browse_weight_file)

    def browse_weight_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "選擇 YOLO 權重檔案",
            "",
            "YOLO 權重檔案 (*.pt);;所有檔案 (*.*)"
        )

        if file_path:
            self.weight_path_edit.setText(file_path)

    def get_weight_path(self):
        return self.weight_path_edit.text().strip()

    def get_confidence(self):
        return float(self.conf_spin.value())

    def set_running_state(self, is_running):
        self.start_btn.setEnabled(not is_running)
        self.stop_btn.setEnabled(is_running)
        self.browse_weight_btn.setEnabled(not is_running)
        self.conf_spin.setEnabled(not is_running)