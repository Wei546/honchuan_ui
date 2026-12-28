# 從 PyQt5.QtWidgets 模組匯入基礎視窗元件、文字標籤與垂直版面配置器類別。
from PyQt5.QtWidgets import (
    # 匯入所有介面的基礎視窗元件類別。
    QWidget,
    # 匯入用於顯示狀態與結果文字的標籤元件。
    QLabel,
    # 匯入垂直排列子元件的版面配置器。
    QVBoxLayout
)


# 定義顯示系統運作狀態、檢測判定結果、幀率與瑕疵數量的面板元件類別。
class StatusPanel(QWidget):
    # 類別文件字串說明狀態資訊面板的顯示職責與不負責的運算項目。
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

    # 定義初始化方法並建立文字標籤元件與配置垂直版面。
    def __init__(self):
        # 呼叫父類別建構子完成 QWidget 初始化。
        super().__init__()

        # 實例化系統狀態、判定結果、FPS 與瑕疵數量的顯示標籤。
        self.create_widgets()
        # 建構並套用面板的垂直排列版面配置。
        self.build_layout()

    # 定義建立各項狀態與檢測結果文字標籤並設定判定文字樣式的方法。
    def create_widgets(self):
        # 建立顯示目前系統運作狀態的文字標籤並設為待機。
        self.status_label = QLabel("狀態：待機")
        # 建立顯示檢測最終判定結果的文字標籤並設為預設佔位符號。
        self.result_label = QLabel("判定：-")
        # 建立顯示即時推論每秒幀數的文字標籤並設為預設佔位符號。
        self.fps_label = QLabel("FPS：-")
        # 建立顯示單張影像檢出瑕疵總數的文字標籤並設為預設佔位符號。
        self.count_label = QLabel("瑕疵數：-")

        # 設定判定結果標籤的樣式表使字體放大為 28 像素並加粗顯示。
        self.result_label.setStyleSheet("""
            QLabel {
                font-size: 28px;
                font-weight: bold;
            }
        """)

    # 定義建立垂直版面配置器並依序加入四個文字標籤元件的方法。
    def build_layout(self):
        # 建立垂直方向排列的版面配置器實例。
        layout = QVBoxLayout()

        # 將系統狀態標籤加入垂直版面最上方。
        layout.addWidget(self.status_label)
        # 將判定結果標籤加入狀態標籤下方。
        layout.addWidget(self.result_label)
        # 將每秒幀數標籤加入判定結果標籤下方。
        layout.addWidget(self.fps_label)
        # 將瑕疵數量標籤加入垂直版面最底部。
        layout.addWidget(self.count_label)

        # 將組裝完成的垂直版面配置套用至當前狀態面板。
        self.setLayout(layout)

    # 定義更新上方系統運作狀態顯示文字的方法。
    def update_status(self, text):
        # 在傳入狀態文字前加上狀態前綴並更新標籤內容。
        self.status_label.setText(f"狀態：{text}")

    # 定義根據外部傳入的檢測結果字典刷新判定、幀率、瑕疵數與文字顏色的方法。
    def update_result(self, result):
        # 從結果字典取得判定狀態字串若不存在則預設為連字號。
        status = result.get("status", "-")
        # 從結果字典取得每秒幀數數值若不存在則預設為 0。
        fps = result.get("fps", 0)
        # 從結果字典取得瑕疵總數量若不存在則預設為 0。
        count = result.get("count", 0)

        # 更新判定結果標籤顯示最新的 OK 或 NG 狀態。
        self.result_label.setText(f"判定：{status}")
        # 更新每秒幀數標籤並格式化為保留一位小數的浮點數。
        self.fps_label.setText(f"FPS：{fps:.1f}")
        # 更新瑕疵數量標籤顯示檢出的瑕疵總數。
        self.count_label.setText(f"瑕疵數：{count}")

        # 根據最新判定結果切換判定標籤的對應警示或正常顏色。
        self.set_result_color(status)

    # 定義依據判定狀態字串設定判定結果標籤字體顏色的方法。
    def set_result_color(self, status):
        # 若判定結果為不合格則將文字顏色設為紅色。
        if status == "NG":
            color = "red"
        # 若判定結果為合格則將文字顏色設為綠色。
        elif status == "OK":
            color = "green"
        # 若為其他未知或初始狀態則將文字顏色設為黑色。
        else:
            color = "black"

        # 動態套用包含對應字體大小、顏色與粗體屬性的樣式表至判定標籤。
        self.result_label.setStyleSheet(f"""
            QLabel {{
                font-size: 28px;
                color: {color};
                font-weight: bold;
            }}
        """)

    # 定義清除舊有檢測數據並將面板所有文字與顏色恢復為初始待機狀態的方法。
    def reset(self):
        # 將系統狀態標籤重設為待機狀態。
        self.status_label.setText("狀態：待機")
        # 將判定結果標籤重設為預設連字號。
        self.result_label.setText("判定：-")
        # 將每秒幀數標籤重設為預設連字號。
        self.fps_label.setText("FPS：-")
        # 將瑕疵數量標籤重設為預設連字號。
        self.count_label.setText("瑕疵數：-")
        # 將判定結果標籤的文字顏色恢復為預設黑色。
        self.set_result_color("-")