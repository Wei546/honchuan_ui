# View/components/log_panel.py

from PyQt5.QtWidgets import QWidget, QTextEdit, QVBoxLayout


class LogPanel(QWidget):
    """
    檢測紀錄面板。

    職責：
    1. 顯示檢測紀錄
    2. 顯示系統訊息
    3. 清除紀錄

    不負責：
    1. 推論
    2. 影像處理
    3. CSV 匯出
    4. 模型管理
    """

    def __init__(self):
        super().__init__()

        self.create_widgets()
        self.build_layout()

    def create_widgets(self):
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setPlaceholderText("檢測紀錄會顯示在這裡")

    def build_layout(self):
        layout = QVBoxLayout()
        layout.addWidget(self.log_box)
        self.setLayout(layout)

    def append(self, message):
        self.log_box.append(str(message))

    def clear(self):
        self.log_box.clear()

    def set_text(self, text):
        self.log_box.setPlainText(str(text))

    def get_text(self):
        return self.log_box.toPlainText()