# 從 PyQt5.QtWidgets 模組匯入群組框、標籤、按鈕、網格排版、浮點數微調框、單行輸入框與檔案對話框元件。
from PyQt5.QtWidgets import (
    # 匯入具有標題外框的群組容器元件。
    QGroupBox,
    # 匯入用於顯示靜態文字說明的標籤元件。
    QLabel,
    # 匯入可點擊觸發操作事件的按鈕元件。
    QPushButton,
    # 匯入以行列網格方式排列控制項的版面配置器。
    QGridLayout,
    # 匯入支援小數點精度調整的數值輸入微調框元件。
    QDoubleSpinBox,
    # 匯入用於顯示或編輯單行文字的輸入框元件。
    QLineEdit,
    # 匯入開啟系統原生檔案選擇視窗的對話框類別。
    QFileDialog
)


# 定義管理 YOLO 即時推論權重路徑、信心門檻與啟停控制項的群組面板元件類別。
class YOLOPanel(QGroupBox):
    # 類別文件字串說明即時推論控制面板的介面職責與不涉及的運算邏輯。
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

    # 定義初始化方法並設定群組標題、建立介面元件、配置網格排版與綁定事件。
    def __init__(self):
        # 呼叫父類別建構子並設定群組外框的標題文字。
        super().__init__("YOLO 即時推論檢測")

        # 建立面板所需的輸入框、微調框與按鈕元件。
        self.create_widgets()
        # 使用網格版面配置排列所有控制項。
        self.build_layout()
        # 連接面板內部的按鈕點擊事件信號。
        self.bind_internal_events()

    # 定義實例化權重路徑輸入框、瀏覽按鈕、信心門檻微調框與啟停按鈕的方法。
    def create_widgets(self):
        # 建立用於顯示已選擇權重檔案路徑的單行文字框。
        self.weight_path_edit = QLineEdit()
        # 設定權重路徑文字框在空白時的預設提示文字。
        self.weight_path_edit.setPlaceholderText("請選擇 YOLO 權重檔案，例如 best.pt")
        # 將權重路徑文字框設為唯讀以防止使用者手動輸入無效路徑。
        self.weight_path_edit.setReadOnly(True)

        # 建立開啟檔案對話框以選取模型權重檔案的按鈕。
        self.browse_weight_btn = QPushButton("瀏覽權重")

        # 建立用於設定偵測信心度門檻的雙精度浮點數微調框。
        self.conf_spin = QDoubleSpinBox()
        # 設定信心度門檻允許調整的最小值為 0.0001 且最大值為 0.95。
        self.conf_spin.setRange(0.0001, 0.95)
        # 設定數值顯示的小數點位數為 4 位。
        self.conf_spin.setDecimals(4)
        # 設定每次點擊上下微調箭頭時的數值增減步幅為 0.0005。
        self.conf_spin.setSingleStep(0.0005)
        # 設定信心度門檻的預設初始值為 0.0500。
        self.conf_spin.setValue(0.0500)

        # 建立觸發開始即時推論檢測的操作按鈕。
        self.start_btn = QPushButton("開始檢測")
        # 建立觸發停止即時推論檢測的操作按鈕。
        self.stop_btn = QPushButton("停止檢測")
        # 在初始待機狀態下將停止檢測按鈕設為停用狀態。
        self.stop_btn.setEnabled(False)

    # 定義使用網格版面配置器依序排列權重設定、信心閾值與啟停按鈕的方法。
    def build_layout(self):
        # 建立二維網格版面配置器實例。
        grid = QGridLayout()

        # 初始化目前排列的網格列索引為 0。
        row = 0
        # 在第 0 列第 0 欄加入 YOLO 權重檔案標題標籤。
        grid.addWidget(QLabel("YOLO 權重檔案"), row, 0)
        # 在第 0 列第 1 欄加入權重路徑唯讀顯示框。
        grid.addWidget(self.weight_path_edit, row, 1)

        # 將網格列索引遞增至第 1 列。
        row += 1
        # 在第 1 列加入橫跨兩欄的瀏覽權重檔案按鈕。
        grid.addWidget(self.browse_weight_btn, row, 0, 1, 2)

        # 將網格列索引遞增至第 2 列。
        row += 1
        # 在第 2 列第 0 欄加入 YOLO 信心閾值標題標籤。
        grid.addWidget(QLabel("YOLO 信心閾值"), row, 0)
        # 在第 2 列第 1 欄加入信心度數值微調框。
        grid.addWidget(self.conf_spin, row, 1)

        # 將網格列索引遞增至第 3 列。
        row += 1
        # 在第 3 列第 0 欄加入開始檢測按鈕。
        grid.addWidget(self.start_btn, row, 0)
        # 在第 3 列第 1 欄加入停止檢測按鈕。
        grid.addWidget(self.stop_btn, row, 1)

        # 將組裝完成的網格版面配置套用至當前群組框面板。
        self.setLayout(grid)

    # 定義將瀏覽權重按鈕的點擊信號連接至檔案選擇對話框方法的方法。
    def bind_internal_events(self):
        # 當使用者點擊瀏覽權重按鈕時觸發開啟檔案選擇視窗的方法。
        self.browse_weight_btn.clicked.connect(self.browse_weight_file)

    # 定義開啟系統檔案選擇對話框並將選取的權重路徑填入顯示框的方法。
    def browse_weight_file(self):
        # 彈出檔案開啟對話框限制篩選副檔名為 .pt 的 YOLO 權重檔案。
        file_path, _ = QFileDialog.getOpenFileName(
            # 指定對話框的父視窗為當前面板。
            self,
            # 設定檔案選擇對話框的視窗標題。
            "選擇 YOLO 權重檔案",
            # 設定對話框開啟時的預設起始目錄為空字串。
            "",
            # 設定檔案類型過濾器優先顯示 PyTorch 權重檔。
            "YOLO 權重檔案 (*.pt);;所有檔案 (*.*)"
        )

        # 若使用者成功選取檔案且路徑非空則更新顯示框文字。
        if file_path:
            # 將選取的權重檔案完整路徑寫入唯讀輸入框中。
            self.weight_path_edit.setText(file_path)

    # 定義取得目前顯示框中權重檔案路徑並去除前後空白字元的方法。
    def get_weight_path(self):
        # 讀取權重路徑輸入框文字並去除首尾空白後回傳。
        return self.weight_path_edit.text().strip()

    # 定義讀取並回傳目前信心度門檻微調框浮點數設定值的方法。
    def get_confidence(self):
        # 取得微調框數值並明確轉換為 Python 浮點數後回傳。
        return float(self.conf_spin.value())

    # 定義根據即時推論執行狀態切換參數控制項與啟停按鈕可用權限的方法。
    def set_running_state(self, is_running):
        # 僅在非推論執行狀態下啟用開始檢測按鈕。
        self.start_btn.setEnabled(not is_running)
        # 僅在推論執行狀態下啟用停止檢測按鈕。
        self.stop_btn.setEnabled(is_running)
        # 在推論執行期間停用瀏覽權重按鈕以防止中途更換模型。
        self.browse_weight_btn.setEnabled(not is_running)
        # 在推論執行期間停用信心閾值微調框以防止參數變動。
        self.conf_spin.setEnabled(not is_running)