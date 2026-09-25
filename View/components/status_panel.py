# View/components/status_panel.py

from PyQt5.QtWidgets import (
    QWidget,
    QLabel,
    QVBoxLayout
)


class StatusPanel(QWidget):
    """
    狀態資訊面板。

    職責：
    1. 顯示系統狀態
    2. 顯示 OK / NG 判定
    3. 顯示 FPS
    4. 顯示瑕疵數量

    不負責：
    1. 推論
    2. 統計計算
    3. 影像處理
    """

    def __init__(self):
        super().__init__()

        self.create_widgets()
        self.build_layout()

    def create_widgets(self):
        self.status_label = QLabel("狀態：待機")
        self.result_label = QLabel("判定：-")
        self.fps_label = QLabel("FPS：-")
        self.count_label = QLabel("瑕疵數：-")

        self.result_label.setStyleSheet("""
            QLabel {
                font-size: 28px;
                font-weight: bold;
            }
        """)

    def build_layout(self):
        layout = QVBoxLayout()

        layout.addWidget(self.status_label)
        layout.addWidget(self.result_label)
        layout.addWidget(self.fps_label)
        layout.addWidget(self.count_label)

        self.setLayout(layout)

    def update_status(self, text):
        self.status_label.setText(f"狀態：{text}")

    def update_result(self, result):
        status = result.get("status", "-")
        fps = result.get("fps", 0)
        count = result.get("count", 0)

        self.result_label.setText(f"判定：{status}")
        self.fps_label.setText(f"FPS：{fps:.1f}")
        self.count_label.setText(f"瑕疵數：{count}")

        self.set_result_color(status)

    def set_result_color(self, status):
        if status == "NG":
            color = "red"
        elif status == "OK":
            color = "green"
        else:
            color = "black"

        self.result_label.setStyleSheet(f"""
            QLabel {{
                font-size: 28px;
                color: {color};
                font-weight: bold;
            }}
        """)

    def reset(self):
        self.status_label.setText("狀態：待機")
        self.result_label.setText("判定：-")
        self.fps_label.setText("FPS：-")
        self.count_label.setText("瑕疵數：-")
        self.set_result_color("-")