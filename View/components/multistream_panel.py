from PyQt5.QtWidgets import (
    QGroupBox,
    QLabel,
    QPushButton,
    QGridLayout,
    QCheckBox,
    QComboBox
)


class MultiStreamPanel(QGroupBox):
    """
    三流 CNN 特徵擷取面板。

    職責：
    1. 提供三流功能選項
    2. 提供特徵擷取按鈕
    3. 提供特徵視覺化與融合按鈕
    4. 顯示三流狀態

    不負責：
    1. PyTorch 模型初始化
    2. VGG16 / GoogLeNet 推論
    3. Sobel 計算
    4. Wavelet fusion
    """

    def __init__(self):
        super().__init__("Multi-Stream CNN 特徵擷取")

        self.create_widgets()
        self.build_layout()

    def create_widgets(self):
        self.stream1_check = QCheckBox("第一流：RGB + VGG16")
        self.stream2_check = QCheckBox("第二流：RGB + GoogLeNet")
        self.stream3_check = QCheckBox("第三流：Gradient + VGG16")

        self.stream1_check.setChecked(True)
        self.stream2_check.setChecked(False)
        self.stream3_check.setChecked(False)

        self.fusion_method_combo = QComboBox()
        self.fusion_method_combo.addItems([
            "None",
            "Sum Fusion",
            "Mean Fusion",
            "Max Fusion",
            "Wavelet Fusion"
        ])

        self.extract_feature_btn = QPushButton("開始特徵擷取")
        self.visualize_feature_btn = QPushButton("特徵圖視覺化")
        self.fusion_btn = QPushButton("執行特徵融合")

        self.visualize_feature_btn.setEnabled(False)
        self.fusion_btn.setEnabled(False)

        self.stream_status_label = QLabel("三流狀態：尚未執行")

    def build_layout(self):
        grid = QGridLayout()

        row = 0
        grid.addWidget(QLabel("選擇特徵流"), row, 0, 1, 2)

        row += 1
        grid.addWidget(self.stream1_check, row, 0, 1, 2)

        row += 1
        grid.addWidget(self.stream2_check, row, 0, 1, 2)

        row += 1
        grid.addWidget(self.stream3_check, row, 0, 1, 2)

        row += 1
        grid.addWidget(QLabel("融合方法"), row, 0)
        grid.addWidget(self.fusion_method_combo, row, 1)

        row += 1
        grid.addWidget(self.extract_feature_btn, row, 0, 1, 2)

        row += 1
        grid.addWidget(self.visualize_feature_btn, row, 0)
        grid.addWidget(self.fusion_btn, row, 1)

        row += 1
        grid.addWidget(self.stream_status_label, row, 0, 1, 2)

        self.setLayout(grid)

    def get_selected_streams(self):
        return {
            "rgb_vgg16": self.stream1_check.isChecked(),
            "rgb_googlenet": self.stream2_check.isChecked(),
            "gradient_vgg16": self.stream3_check.isChecked()
        }

    def get_fusion_method(self):
        return self.fusion_method_combo.currentText()

    def update_stream_status(self, text):
        self.stream_status_label.setText(f"三流狀態：{text}")

    def set_feature_ready(self, ready):
        self.visualize_feature_btn.setEnabled(ready)
        self.fusion_btn.setEnabled(ready)

    def set_running_state(self, is_running):
        self.extract_feature_btn.setEnabled(not is_running)
        self.stream1_check.setEnabled(not is_running)
        self.stream2_check.setEnabled(not is_running)
        self.stream3_check.setEnabled(not is_running)
        self.fusion_method_combo.setEnabled(not is_running)