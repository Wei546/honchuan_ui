# 從 PyQt5.QtCore 模組匯入 Qt 列舉常數用於設定純文字顯示格式與選取旗標。
from PyQt5.QtCore import Qt
# 從 PyQt5.QtWidgets 模組匯入視窗元件、標籤、水平與垂直排版、按鈕、進度條、表格與表頭類別。
from PyQt5.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout, QPushButton, QProgressBar,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView,
)


# 定義顯示訓練進度、評估指標與最終輸出檔案位置的視圖元件類別。
class TrainingProgressView(QWidget):
    # 類別文件字串說明此視圖僅負責呈現外部傳入的進度與指標而不自行計算。
    """Display externally supplied progress and metrics, never calculate them."""

    # 定義評估指標表格各欄位對應的資料字典鍵名順序元組。
    METRIC_KEYS = ("run", "split", "class_name", "precision", "recall", "f1", "ap50")

    # 定義初始化方法並建立進度顯示元件與組裝畫面版面配置。
    def __init__(self):
        # 呼叫父類別建構子完成 QWidget 初始化。
        super().__init__()
        # 建立狀態標籤、進度條、按鈕、指標表格與輸出路徑標籤。
        self.create_widgets()
        # 建構並套用頁面的垂直與水平混合版面配置。
        self.build_layout()

    # 定義實例化進度條、控制按鈕、評估指標表格與輸出路徑顯示標籤的方法。
    def create_widgets(self):
        # 建立顯示目前訓練流程狀態的文字標籤並設定初始提示文字。
        self.status_label = QLabel("狀態：尚未連接訓練 Controller")
        # 啟用狀態文字標籤的自動換行功能以完整顯示較長訊息。
        self.status_label.setWordWrap(True)
        # 建立顯示目前訓練回合次序與總回合數的文字標籤。
        self.run_label = QLabel("訓練次數：- / -")
        # 建立顯示單回合訓練迭代週期進度的進度條元件。
        self.epoch_progress = QProgressBar()
        # 設定進度條的初始數值範圍為 0 到 100。
        self.epoch_progress.setRange(0, 100)
        # 將進度條的初始進度值設為 0。
        self.epoch_progress.setValue(0)
        # 設定進度條的文字顯示格式為目前週期數除以總週期數。
        self.epoch_progress.setFormat("Epoch：%v / %m")
        # 建立觸發開始訓練任務的操作按鈕。
        self.start_btn = QPushButton("開始訓練")
        # 建立觸發停止訓練任務的操作按鈕。
        self.stop_btn = QPushButton("停止訓練")
        # 在尚未連接控制器前預設將開始訓練按鈕設為停用狀態。
        self.start_btn.setEnabled(False)
        # 設定開始訓練按鈕的滑鼠懸停提示說明文字。
        self.start_btn.setToolTip("待 Controller 接上驗證與訓練流程後啟用。")
        # 在初始待機狀態下預設將停止訓練按鈕設為停用狀態。
        self.stop_btn.setEnabled(False)
        # 建立零列且欄數等於指標鍵名數量的評估指標表格元件。
        self.metrics_table = QTableWidget(0, len(self.METRIC_KEYS))
        # 設定評估指標表格頂端水平表頭的各欄位顯示標題。
        self.metrics_table.setHorizontalHeaderLabels([
            "訓練次序", "資料分組", "類別 / 平均", "Precision", "Recall", "F1-score", "AP@50 / mAP@50",
        ])
        # 停用表格儲存格的雙擊與按鍵編輯功能以保持數據唯讀。
        self.metrics_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        # 設定水平表頭依據儲存格內容自動調整各欄位寬度。
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        # 建立顯示最終 Excel 報表與 三階段結果目錄路徑的文字標籤。
        self.output_label = QLabel("Excel：尚未產生\n三階段結果：尚未產生")
        # 啟用輸出路徑標籤的自動換行功能以完整顯示長路徑。
        self.output_label.setWordWrap(True)
        # 強制輸出路徑標籤以純文字格式渲染避免路徑字元被誤判為標籤。
        self.output_label.setTextFormat(Qt.PlainText)
        # 允許使用者以滑鼠拖曳選取輸出路徑文字以便複製使用。
        self.output_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

    # 定義組裝狀態列、進度條、啟停按鈕列、指標表格與輸出路徑區的方法。
    def build_layout(self):
        # 為當前進度視圖建立垂直方向的主版面配置器。
        layout = QVBoxLayout(self)
        # 將狀態顯示標籤加入主垂直配置頂端。
        layout.addWidget(self.status_label)
        # 將訓練次數標籤加入狀態標籤下方。
        layout.addWidget(self.run_label)
        # 將迭代週期進度條加入訓練次數標籤下方。
        layout.addWidget(self.epoch_progress)
        # 建立放置開始與停止訓練按鈕的水平版面配置器。
        buttons = QHBoxLayout()
        # 將開始訓練按鈕加入水平按鈕列。
        buttons.addWidget(self.start_btn)
        # 將停止訓練按鈕加入水平按鈕列。
        buttons.addWidget(self.stop_btn)
        # 將按鈕水平版面配置加入主垂直配置中。
        layout.addLayout(buttons)
        # 將評估指標表格加入主配置並設定延展係數為 1 以占滿主要高度。
        layout.addWidget(self.metrics_table, 1)
        # 將輸出檔案路徑標籤加入主垂直配置最底部。
        layout.addWidget(self.output_label)

    # 定義以純文字格式更新上方即時訓練狀態標籤文字的方法。
    def update_status(self, text):
        # 確保狀態標籤採用純文字格式渲染以免內容被解析為 HTML。
        self.status_label.setTextFormat(Qt.PlainText)
        # 在傳入文字前加上狀態前綴並更新標籤顯示內容。
        self.status_label.setText("狀態：" + str(text))

    # 定義根據目前回合次序與迭代週期數刷新文字標籤與進度條的方法。
    def update_progress(self, run, runs, epoch, epochs):
        # 更新訓練次數標籤顯示目前回合與總回合數。
        self.run_label.setText(f"訓練次數：{run} / {runs}")
        # 設定進度條最大值為總週期數並確保至少為 1。
        self.epoch_progress.setRange(0, max(1, int(epochs)))
        # 將目前週期數限制在零與最大值之間並更新進度條位置。
        self.epoch_progress.setValue(max(0, min(int(epoch), max(1, int(epochs)))))

    # 定義將外部傳入的評估指標字典清單格式化並填入表格元件的方法。
    def set_metrics(self, rows):
        # 根據傳入的資料列筆數設定表格的總列數。
        self.metrics_table.setRowCount(len(rows))
        # 依序走訪每一筆指標資料字典及其列索引位置。
        for row_index, row in enumerate(rows):
            # 依序走訪預定義的欄位鍵名及其欄索引位置。
            for column, key in enumerate(self.METRIC_KEYS):
                # 從目前資料列字典中取得對應欄位的數值。
                value = row.get(key)
                # 將空值轉為連字號、浮點數格式化為四位小數、其餘轉為字串。
                text = "-" if value is None else (f"{value:.4f}" if isinstance(value, float) else str(value))
                # 建立包含格式化文字的表格項目並填入指定的儲存格位置。
                self.metrics_table.setItem(row_index, column, QTableWidgetItem(text))

    # 定義在訓練與匯出完成後更新顯示最終報表與結果資料夾路徑的方法。
    def set_output_paths(self, excel_path, results_dir):
        # 將 Excel 報表與 三階段結果目錄路徑組合為兩行文字並顯示。
        self.output_label.setText(f"Excel：{excel_path}\n三階段結果：{results_dir}")

    # 定義清除上一批訓練紀錄並將狀態、進度條、表格與路徑重設為初始值的方法。
    def reset(self):
        # 將狀態標籤文字重設為待機狀態。
        self.update_status("待機")
        # 將訓練次數標籤重設為初始佔位符號。
        self.run_label.setText("訓練次數：- / -")
        # 將迭代週期進度條數值歸零。
        self.epoch_progress.setValue(0)
        # 清空評估指標表格中的所有資料列。
        self.metrics_table.setRowCount(0)
        # 將輸出檔案路徑標籤恢復為尚未產生的預設提示文字。
        self.output_label.setText("Excel：尚未產生\n三階段結果：尚未產生")