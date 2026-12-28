# 從 PyQt5.QtWidgets 模組匯入群組框、表單排版、單行輸入框、按鈕、水平排版、核取方塊與檔案對話框元件。
from PyQt5.QtWidgets import (
    QGroupBox, QFormLayout, QLineEdit, QPushButton, QHBoxLayout,
    QCheckBox, QFileDialog,
)


# 定義管理訓練專案目錄、結果目錄與續訓權重設定的群組面板介面類別。
class TrainingOutputPanel(QGroupBox):
    # 類別文件字串說明此面板負責專案與結果路徑設定而不執行實際檔案寫入。
    """Project, result destination and resume source, without file writes."""

    # 定義初始化方法並建立輸出設定元件、配置版面、連接事件與套用初始續訓狀態。
    def __init__(self):
        # 呼叫父類別建構子並設定群組外框標題為儲存與續訓。
        super().__init__("儲存與續訓")
        # 實例化專案路徑、結果路徑與續訓相關的輸入框與按鈕元件。
        self.create_widgets()
        # 使用表單與水平版面配置排列所有輸出設定控制項。
        self.build_layout()
        # 綁定路徑選擇按鈕點擊與續訓核取方塊切換事件信號。
        self.bind_internal_events()
        # 根據初始續訓核取方塊狀態更新各欄位的啟用與停用狀態。
        self.update_resume_state()

    # 定義建立專案目錄、結果目錄、續訓核取方塊與檢查點路徑元件的方法。
    def create_widgets(self):
        # 建立用於顯示或輸入訓練專案儲存目錄路徑的單行文字框。
        self.project_edit = QLineEdit()
        # 建立開啟資料夾選擇對話框以選取專案目錄的按鈕。
        self.project_btn = QPushButton("選擇位置")
        # 建立用於顯示或輸入訓練結果輸出目錄路徑的單行文字框。
        self.results_edit = QLineEdit()
        # 建立開啟資料夾選擇對話框以選取結果目錄的按鈕。
        self.results_btn = QPushButton("選擇位置")
        # 建立控制是否從既有權重檔接續訓練的核取方塊元件。
        self.resume_check = QCheckBox("從 checkpoint 繼續訓練")
        # 建立用於顯示或輸入續訓檢查點權重檔案路徑的單行文字框。
        self.checkpoint_edit = QLineEdit()
        # 建立開啟檔案選擇對話框以選取檢查點權重檔的按鈕。
        self.checkpoint_btn = QPushButton("選擇 checkpoint")

    # 定義建立表單版面配置並將專案目錄、結果目錄與續訓控制項依序排入的方法。
    def build_layout(self):
        # 為當前面板實例化表單版面配置器。
        layout = QFormLayout(self)
        # 設定當視窗寬度較窄時自動將過長的表單列換行顯示。
        layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        # 依序走訪專案位置與訓練結果位置兩組標籤、輸入框與按鈕元件。
        for label, edit, button in [
            ("Project 位置", self.project_edit, self.project_btn),
            ("訓練結果位置", self.results_edit, self.results_btn),
        ]:
            # 建立放置路徑輸入框與瀏覽按鈕的水平版面配置器。
            row = QHBoxLayout()
            # 將路徑文字輸入框加入水平列中。
            row.addWidget(edit)
            # 將選擇位置按鈕加入水平列中。
            row.addWidget(button)
            # 將標題標籤與水平控制列新增為表單中的一列。
            layout.addRow(label, row)
        # 將從 checkpoint 繼續訓練核取方塊獨立加入表單的一列。
        layout.addRow(self.resume_check)
        # 建立放置檢查點路徑輸入框與選擇按鈕的水平版面配置器。
        row = QHBoxLayout()
        # 將檢查點檔案路徑輸入框加入水平列中。
        row.addWidget(self.checkpoint_edit)
        # 將選擇 checkpoint 按鈕加入水平列中。
        row.addWidget(self.checkpoint_btn)
        # 將 Checkpoint 標題標籤與水平控制列新增為表單的最後一列。
        layout.addRow("Checkpoint", row)

    # 定義連接三個路徑選擇按鈕點擊信號與續訓核取方塊切換信號的方法。
    def bind_internal_events(self):
        # 當點擊專案位置選擇按鈕時開啟專案目錄選擇對話框。
        self.project_btn.clicked.connect(self.select_project)
        # 當點擊訓練結果位置選擇按鈕時開啟結果目錄選擇對話框。
        self.results_btn.clicked.connect(self.select_results)
        # 當點擊選擇 checkpoint 按鈕時開啟權重檔案選擇對話框。
        self.checkpoint_btn.clicked.connect(self.select_checkpoint)
        # 當續訓核取方塊勾選狀態改變時觸發更新欄位啟用狀態方法。
        self.resume_check.toggled.connect(self.update_resume_state)

    # 定義開啟目錄選擇對話框並將選取的專案儲存目錄填入輸入框的方法。
    def select_project(self):
        # 彈出系統資料夾選擇視窗讓使用者選取 Project 儲存位置。
        path = QFileDialog.getExistingDirectory(self, "選擇 Project 儲存位置")
        # 若使用者確實選取目錄且路徑非空則更新專案路徑輸入框文字。
        if path:
            self.project_edit.setText(path)

    # 定義開啟目錄選擇對話框並將選取的訓練結果儲存目錄填入輸入框的方法。
    def select_results(self):
        # 彈出系統資料夾選擇視窗讓使用者選取訓練結果儲存位置。
        path = QFileDialog.getExistingDirectory(self, "選擇訓練結果儲存位置")
        # 若使用者確實選取目錄且路徑非空則更新結果路徑輸入框文字。
        if path:
            self.results_edit.setText(path)

    # 定義開啟檔案選擇對話框並將選取的續訓權重檔路徑填入輸入框的方法。
    def select_checkpoint(self):
        # 彈出系統檔案開啟視窗限制篩選副檔名為 .pt 的權重檔案。
        path, _ = QFileDialog.getOpenFileName(self, "選擇續訓 checkpoint", "", "Checkpoint (*.pt)")
        # 若使用者確實選取檔案且路徑非空則更新檢查點路徑輸入框文字。
        if path:
            self.checkpoint_edit.setText(path)

    # 定義根據是否勾選續訓模式來互斥切換檢查點欄位與輸出目錄欄位的方法。
    def update_resume_state(self):
        # 取得目前是否勾選從 checkpoint 繼續訓練的布林狀態。
        resume = self.resume_check.isChecked()
        # 僅在勾選續訓模式時啟用檢查點路徑輸入框。
        self.checkpoint_edit.setEnabled(resume)
        # 僅在勾選續訓模式時啟用選擇 checkpoint 按鈕。
        self.checkpoint_btn.setEnabled(resume)
        # 走訪專案與結果目錄的四個控制項並在續訓模式下將其停用。
        for widget in (self.project_edit, self.project_btn, self.results_edit, self.results_btn):
            # 僅在非續訓的新訓練模式下啟用目錄選擇欄位與按鈕。
            widget.setEnabled(not resume)

    # 定義收集輸出與續訓設定並整理為字典格式的方法。
    def get_config(self):
        # 取得目前是否勾選續訓模式的布林值。
        resume = self.resume_check.isChecked()
        # 回傳包含專案目錄、結果目錄、保存旗標、續訓狀態與檢查點路徑的設定字典。
        return {
            # 取得專案儲存目錄路徑並去除前後空白字元。
            "project_dir": self.project_edit.text().strip(),
            # 取得訓練結果儲存目錄路徑並去除前後空白字元。
            "results_dir": self.results_edit.text().strip(),
            # 固定啟用訓練檢查點權重保存功能。
            "save": True,
            # 記錄是否為接續既有訓練模式的布林旗標。
            "resume": resume,
            # 僅在續訓模式下回傳去除空白的檢查點路徑否則回傳空字串。
            "checkpoint_path": self.checkpoint_edit.text().strip() if resume else "",
        }

    # 定義根據訓練任務是否正在執行來鎖定或解鎖整個輸出設定面板的方法。
    def set_running_state(self, is_running):
        # 當訓練正在執行時停用整個儲存與續訓面板以防止修改路徑設定。
        self.setEnabled(not is_running)