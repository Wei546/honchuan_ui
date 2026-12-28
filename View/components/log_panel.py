# 從 PyQt5.QtWidgets 模組匯入基礎視窗元件、多行文字編輯器與垂直版面配置器類別。
from PyQt5.QtWidgets import QWidget, QTextEdit, QVBoxLayout


# 定義集中顯示檢測紀錄與系統運作訊息的日誌面板元件類別。
class LogPanel(QWidget):
    # 類別文件字串說明檢測紀錄面板的顯示職責與不負責的底層處理項目。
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

    # 定義初始化方法並建立唯讀日誌文字框與配置垂直版面。
    def __init__(self):
        # 呼叫父類別建構子完成 QWidget 初始化。
        super().__init__()

        # 實例化唯讀的多行日誌顯示文字框元件。
        self.create_widgets()
        # 建構並套用使文字區填滿整個面板的垂直版面配置。
        self.build_layout()

    # 定義建立唯讀多行文字編輯器並設定預設提示文字的方法。
    def create_widgets(self):
        # 建立用於顯示歷史紀錄訊息的多行文字編輯器元件。
        self.log_box = QTextEdit()
        # 將文字編輯器設為唯讀模式以防止使用者手動修改日誌紀錄。
        self.log_box.setReadOnly(True)
        # 設定文字編輯器在空白狀態下的預設佔位提示文字。
        self.log_box.setPlaceholderText("檢測紀錄會顯示在這裡")

    # 定義建立垂直版面配置器並將日誌文字區加入面板的方法。
    def build_layout(self):
        # 建立垂直方向排列的版面配置器實例。
        layout = QVBoxLayout()
        # 將多行日誌文字框加入垂直版面配置中。
        layout.addWidget(self.log_box)
        # 將組裝完成的垂直版面配置套用至當前日誌面板。
        self.setLayout(layout)

    # 定義將傳入訊息轉換為字串並附加至現有日誌末端的方法。
    def append(self, message):
        # 將訊息轉為字串型別並以新段落方式附加顯示於文字框底部。
        self.log_box.append(str(message))

    # 定義清除日誌文字框中所有已顯示紀錄內容的方法。
    def clear(self):
        # 清空多行文字編輯器內的全部文字內容。
        self.log_box.clear()

    # 定義以指定純文字內容完整取代目前日誌文字框內容的方法。
    def set_text(self, text):
        # 將傳入文字轉為字串並以純文字模式覆寫文字框內容。
        self.log_box.setPlainText(str(text))

    # 定義讀取並回傳目前日誌文字框內所有純文字內容的方法。
    def get_text(self):
        # 擷取多行文字編輯器中的全部純文字內容並回傳。
        return self.log_box.toPlainText()