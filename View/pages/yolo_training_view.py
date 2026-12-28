# 從 PyQt5.QtCore 模組匯入 Qt 列舉常數用於設定排版方向與純文字格式。
from PyQt5.QtCore import Qt
# 從 PyQt5.QtWidgets 模組匯入視窗元件、版面配置、捲動區域、分隔器與對話框類別。
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QScrollArea, QSplitter, QMessageBox,
)
# 從 View.components.log_panel 模組匯入日誌顯示面板元件。
from View.components.log_panel import LogPanel
# 從 View.components.training_dataset_panel 模組匯入訓練資料集設定面板元件。
from View.components.training_dataset_panel import TrainingDatasetPanel
# 從 View.components.training_settings_panel 模組匯入訓練超參數設定面板元件。
from View.components.training_settings_panel import TrainingSettingsPanel
# 從 View.components.training_output_panel 模組匯入訓練輸出與續訓設定面板元件。
from View.components.training_output_panel import TrainingOutputPanel
# 從 View.components.training_progress_view 模組匯入訓練進度與指標顯示元件。
from View.components.training_progress_view import TrainingProgressView


# 定義整合 YOLO 訓練參數設定、即時進度與執行日誌的主視圖元件類別。
class YOLOTrainingView(QWidget):
    # 類別文件字串說明此視圖負責組合子面板並提供控制器更新介面的公開方法。
    """Compose components and expose Controller-facing display methods."""

    # 定義初始化方法並建立介面元件、配置版面與綁定內部事件。
    def __init__(self):
        # 呼叫父類別建構子完成 QWidget 初始化。
        super().__init__()
        # 初始化任務執行狀態旗標為 False。
        self._running = False
        # 初始化控制器就緒狀態旗標為 False。
        self._controller_ready = False
        # 建立所有子設定面板與顯示元件實例。
        self.create_components()
        # 建構頁面的分隔器與捲動區域版面配置。
        self.build_layout()
        # 連接視圖內部的互動控制項事件信號。
        self.bind_internal_events()

    # 定義實例化資料集、超參數、輸出設定、進度表與日誌面板的方法。
    def create_components(self):
        # 建立訓練資料集選擇面板元件。
        self.dataset_panel = TrainingDatasetPanel()
        # 建立訓練超參數設定面板元件。
        self.settings_panel = TrainingSettingsPanel()
        # 建立訓練輸出路徑與續訓選項面板元件。
        self.output_panel = TrainingOutputPanel()
        # 建立訓練進度條與評估指標顯示視圖元件。
        self.progress_view = TrainingProgressView()
        # 建立訓練流程日誌記錄面板元件。
        self.log_panel = LogPanel()
        # 設定日誌文字方塊的預設佔位提示文字。
        self.log_panel.log_box.setPlaceholderText("訓練流程紀錄")
        # 停用富文本解析以確保日誌僅以純文字形式顯示。
        self.log_panel.log_box.setAcceptRichText(False)
        # 限制日誌文字方塊最多保留五千行段落以避免記憶體無限增長。
        self.log_panel.log_box.document().setMaximumBlockCount(5000)

    # 定義將左側設定區與右側進度日誌區放入水平分隔容器的方法。
    def build_layout(self):
        # 為當前主視圖建立垂直方向的主版面配置器。
        root = QVBoxLayout(self)
        # 依執行順序列出每個階段的輸入及產物。
        stages = QHBoxLayout()
        for title, detail in [
            ("1.YOLO-cls",""),
            ("2.YOLO-det",""),
            ("3.SqueezeNet",""),
        ]:
            label = QLabel(f"<b>{title}</b><br>{detail}")
            label.setAlignment(Qt.AlignCenter)
            label.setWordWrap(True)
            label.setStyleSheet("background:#eaf1f9;color:#16365d;padding:8px;border-radius:5px")
            stages.addWidget(label, 1)
        root.addLayout(stages)
        # 建立預設為水平排列的可拖曳分隔容器。
        self.splitter = QSplitter(Qt.Horizontal)
        # 建立容納左側所有設定面板的容器元件。
        settings = QWidget()
        # 為左側設定容器建立垂直版面配置器。
        settings_layout = QVBoxLayout(settings)
        # 將資料集設定面板加入左側垂直版面配置。
        settings_layout.addWidget(self.dataset_panel)
        # 將訓練參數設定面板加入左側垂直版面配置。
        settings_layout.addWidget(self.settings_panel)
        # 將輸出設定面板加入左側垂直版面配置。
        settings_layout.addWidget(self.output_panel)
        # 在左側設定面板下方加入彈性空間以將面板向上對齊。
        settings_layout.addStretch()
        # 建立捲動區域元件以在視窗高度不足時提供垂直捲動條。
        self.settings_scroll = QScrollArea()
        # 允許捲動區域內的子元件隨視窗寬度自動調整大小。
        self.settings_scroll.setWidgetResizable(True)
        # 將左側設定容器放入捲動區域中。
        self.settings_scroll.setWidget(settings)
        # 建立容納右側進度與日誌面板的顯示區容器元件。
        display = QWidget()
        # 為右側顯示區容器建立垂直版面配置器。
        display_layout = QVBoxLayout(display)
        # 將訓練進度與指標元件加入右側配置並給予比例權重 3。
        display_layout.addWidget(self.progress_view, 3)
        # 在日誌面板上方加入訓練流程紀錄標題標籤。
        display_layout.addWidget(QLabel("訓練流程紀錄"))
        # 將訓練日誌面板加入右側配置並給予比例權重 1。
        display_layout.addWidget(self.log_panel, 1)
        # 將左側設定捲動區域加入分隔容器。
        self.splitter.addWidget(self.settings_scroll)
        # 將右側進度與日誌顯示區加入分隔容器。
        self.splitter.addWidget(display)
        # 禁止使用者拖曳分隔線將任一側子面板完全摺疊隱藏。
        self.splitter.setChildrenCollapsible(False)
        # 設定左側設定區在分隔容器中的預設寬度伸縮比例為 2。
        self.splitter.setStretchFactor(0, 2)
        # 設定右側顯示區在分隔容器中的預設寬度伸縮比例為 3。
        self.splitter.setStretchFactor(1, 3)
        # 將組裝完成的分隔容器加入主視圖版面配置中。
        root.addWidget(self.splitter)

    # 定義綁定續訓核取方塊狀態切換信號以更新欄位可編輯狀態的方法。
    def bind_internal_events(self):
        # 當續訓核取方塊勾選狀態改變時觸發輸入狀態更新方法。
        self.output_panel.resume_check.toggled.connect(self.update_input_state)

    # 定義覆寫視窗大小變更事件以在小於 900 像素時自動切換為上下排版的方法。
    def resizeEvent(self, event):
        # 呼叫父類別的視窗大小變更事件處理方法。
        super().resizeEvent(event)
        # 若頁面寬度小於 900 像素則改用垂直上下排列否則維持水平左右排列。
        self.splitter.setOrientation(Qt.Vertical if self.width() < 900 else Qt.Horizontal)

    # 定義從三個設定面板收集並整合成完整訓練設定字典的方法。
    def get_training_config(self):
        # 回傳包含資料集、訓練參數與輸出設定三個子字典的完整設定。
        return {
            # 取得資料集面板的設定字典。
            "dataset": self.dataset_panel.get_config(),
            # 取得訓練參數面板的設定字典。
            "training": self.settings_panel.get_config(),
            # 取得輸出與續訓面板的設定字典。
            "output": self.output_panel.get_config(),
        }

    # 定義僅在非執行中且非續訓模式下允許外部更換資料集來源的方法。
    def set_dataset_source(self, folder, classes_path=""):
        # 方法文件字串說明此介面預留給未來標註控制器呼叫而非頁面直接匯入。
        """Entry point for a future annotation Controller, not a page import."""
        # 若目前正在訓練或已勾選續訓模式則拋出執行時期錯誤禁止更換資料集。
        if self._running or self.output_panel.resume_check.isChecked():
            raise RuntimeError("訓練或續訓模式下不可更換資料集")
        # 將新的資料集資料夾與類別檔案路徑套用至資料集面板。
        self.dataset_panel.set_dataset_source(folder, classes_path)

    # 定義設定控制器就緒狀態並同步刷新頁面控制項可用權限的方法。
    def set_controller_ready(self, ready):
        # 將就緒參數轉換為布林值並儲存。
        self._controller_ready = bool(ready)
        # 根據最新狀態更新所有輸入欄位與按鈕的啟用狀態。
        self.update_input_state()

    # 定義同步更新任務執行狀態並刷新頁面控制項可用權限的方法。
    def set_running_state(self, is_running):
        # 將執行狀態參數轉換為布林值並儲存。
        self._running = bool(is_running)
        # 根據最新執行狀態更新所有輸入欄位與按鈕的啟用狀態。
        self.update_input_state()

    # 定義依執行狀態與續訓模式統一切換各面板輸入鎖定與啟停按鈕的方法。
    def update_input_state(self):
        # 取得目前是否勾選續訓模式的布林狀態。
        resume = self.output_panel.resume_check.isChecked()
        # 在執行中或續訓模式下鎖定資料集面板的輸入控制項。
        self.dataset_panel.set_running_state(self._running or resume)
        # 在執行中或續訓模式下鎖定訓練參數面板的輸入控制項。
        self.settings_panel.set_running_state(self._running or resume)
        # 僅在訓練任務執行中鎖定輸出面板的輸入控制項。
        self.output_panel.set_running_state(self._running)
        # 僅在控制器就緒且非執行中狀態時啟用開始訓練按鈕。
        self.progress_view.start_btn.setEnabled(self._controller_ready and not self._running)
        # 僅在訓練任務執行中狀態時啟用停止訓練按鈕。
        self.progress_view.stop_btn.setEnabled(self._running)

    # 定義更新進度面板狀態文字並同步寫入訓練日誌的方法。
    def update_status_text(self, text):
        # 更新進度面板上的即時狀態標籤文字。
        self.progress_view.update_status(text)
        # 將相同的狀態訊息附加記錄到下方日誌面板中。
        self.log_message(text)

    # 定義將外部訊息進行 HTML 跳脫處理後安全附加至訓練日誌的方法。
    def log_message(self, message):
        # 從標準函式庫匯入 escape 函式用於跳脫特殊符號。
        from html import escape
        # 將訊息轉為字串並跳脫 HTML 特殊字元後附加到日誌面板。
        self.log_panel.append(escape(str(message)))

    # 定義將目前訓練回合數與迭代週期數傳遞給進度面板更新的方法。
    def update_progress(self, run, runs, epoch, epochs):
        # 呼叫進度視圖的更新方法刷新回合與週期進度條顯示。
        self.progress_view.update_progress(run, runs, epoch, epochs)

    # 定義將評估指標資料列清單傳遞給進度面板表格更新的方法。
    def set_metrics(self, rows):
        # 呼叫進度視圖的設定指標方法刷新評估結果表格。
        self.progress_view.set_metrics(rows)

    # 定義清除進度面板數據與清空日誌文字方塊的方法。
    def reset_training_status(self):
        # 重設進度條、狀態文字與指標表格為初始狀態。
        self.progress_view.reset()
        # 清空日誌面板中的所有歷史紀錄文字。
        self.log_panel.clear()

    # 定義在所有訓練與報表匯出完成後更新介面並彈出完成對話框的方法。
    def show_training_complete(self, excel_path, results_dir):
        # 方法文件字串說明僅在所有回合、評估與 Excel 匯出皆成功後呼叫此方法。
        """Call only after all runs, evaluation and Excel export succeed."""
        # 將頁面恢復為非執行中可操作狀態。
        self.set_running_state(False)
        # 將產生的 Excel 報表與結果資料夾路徑顯示在進度面板上。
        self.progress_view.set_output_paths(excel_path, results_dir)
        # 更新狀態列並記錄訓練與匯出完成的訊息。
        self.update_status_text("訓練與 Excel 匯出完成")
        # 建立依附於當前視圖的訊息對話框實例。
        dialog = QMessageBox(self)
        # 設定對話框不顯示預設系統圖示。
        dialog.setIcon(QMessageBox.NoIcon)
        # 設定訊息對話框的視窗標題文字。
        dialog.setWindowTitle("訓練完成")
        # 設定對話框訊息文字採用純文字格式渲染。
        dialog.setTextFormat(Qt.PlainText)
        # 設定包含報表與結果資料夾路徑的完整提示內容。
        dialog.setText(f"訓練完成。\nExcel：{excel_path}\n三階段結果：{results_dir}")
        # 設定對話框僅提供確定按鈕供使用者關閉提示。
        dialog.setStandardButtons(QMessageBox.Ok)
        # 以模態方式顯示對話框並等待使用者點擊確認。
        dialog.exec_()