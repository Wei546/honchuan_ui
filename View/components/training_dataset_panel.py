# 從 PyQt5.QtWidgets 模組匯入群組框、表單排版、單行輸入框、按鈕、水平排版、下拉選單、整數微調框與檔案對話框元件。
from PyQt5.QtWidgets import (
    QGroupBox, QFormLayout, QLineEdit, QPushButton, QHBoxLayout,
    QComboBox, QSpinBox, QFileDialog,
)


# 定義管理訓練資料來源路徑、類別定義檔與資料集拆分參數的群組面板介面類別。
class TrainingDatasetPanel(QGroupBox):
    # 類別文件字串說明此面板僅負責收集資料集輸入參數而不執行掃描或拆分運算。
    """Dataset inputs only; scanning and splitting belong to the Model."""

    # 定義初始化方法並建立資料集設定欄位、配置表單版面與連接瀏覽按鈕事件。
    def __init__(self):
        # 呼叫父類別建構子並設定群組外框標題為資料集與拆分。
        super().__init__("資料集與拆分")
        # 實例化資料夾路徑、類別檔案路徑、拆分比例與訓練次數控制項。
        self.create_widgets()
        # 使用表單與水平版面配置器排列所有資料集設定欄位。
        self.build_layout()
        # 綁定資料夾與類別檔案選擇按鈕的點擊事件信號。
        self.bind_internal_events()

    # 定義建立資料夾路徑、類別檔路徑、拆分比例下拉選單與訓練次數微調框的方法。
    def create_widgets(self):
        # 建立用於顯示或輸入資料集根目錄路徑的單行文字框。
        self.folder_edit = QLineEdit()
        # 匯入既有資料時鎖定比例以沿用原始分組。
        self.mode = QComboBox()
        self.mode.addItem("從 images、labels 與 data.yaml 建立", "raw")
        self.mode.addItem("匯入已切分的三階段資料", "prepared")
        self.prepare_btn = QPushButton("只準備資料集")
        # 建立開啟資料夾選擇對話框以選取資料集目錄的按鈕。
        self.folder_btn = QPushButton("選擇資料夾")
        # 建立用於顯示或輸入類別定義檔案路徑的單行文字框。
        self.classes_edit = QLineEdit()
        # 建立開啟檔案選擇對話框以選取類別名稱定義檔的按鈕。
        self.classes_btn = QPushButton("選擇類別檔")
        # 設定類別檔路徑文字框在空白時的預設提示文字。
        self.classes_edit.setPlaceholderText("data.yaml 或 classes.txt")
        # 建立用於選擇訓練、驗證與測試集拆分比例的下拉選單。
        self.split_combo = QComboBox()
        # 將八成訓練資料的比例放在第一項作為預設值。
        self.split_combo.addItem("8:1:1", (8, 1, 1))
        # 保留兩成測試資料的切分選項。
        self.split_combo.addItem("7:1:2", (7, 1, 2))
        # 建立用於設定獨立重複訓練回合數的整數微調框元件。
        self.runs_spin = QSpinBox()
        # 設定獨立訓練次數允許調整的最小值為 1 且最大值為 5。
        self.runs_spin.setRange(1, 5)

    # 定義建立表單版面配置器並將資料夾、類別檔、拆分比例與訓練次數排入的方法。
    def build_layout(self):
        # 為當前面板實例化表單版面配置器。
        layout = QFormLayout(self)
        # 設定當視窗寬度不足時自動將過長的表單列換行顯示。
        layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        # 建立放置資料集路徑輸入框與選擇按鈕的水平版面配置器。
        folder_row = QHBoxLayout()
        # 將資料集目錄文字輸入框加入水平列中。
        folder_row.addWidget(self.folder_edit)
        # 將選擇資料夾按鈕加入水平列中。
        folder_row.addWidget(self.folder_btn)
        # 建立放置類別檔路徑輸入框與選擇按鈕的水平版面配置器。
        classes_row = QHBoxLayout()
        # 將類別檔案文字輸入框加入水平列中。
        classes_row.addWidget(self.classes_edit)
        # 將選擇類別檔按鈕加入水平列中。
        classes_row.addWidget(self.classes_btn)
        # 將資料集位置標題標籤與水平控制列新增為表單第一列。
        layout.addRow("匯入方式", self.mode)
        layout.addRow("資料集位置", folder_row)
        # 將類別名稱來源標題標籤與水平控制列新增為表單第二列。
        layout.addRow("類別名稱來源", classes_row)
        # 將資料集拆分比例標題標籤與下拉選單新增為表單第三列。
        layout.addRow("Train:Valid:Test", self.split_combo)
        # 將獨立訓練次數標題標籤與微調框新增為表單第四列。
        layout.addRow("固定分組訓練次數", self.runs_spin)
        layout.addRow(self.prepare_btn)

    # 定義連接選擇資料夾與選擇類別檔按鈕點擊信號的方法。
    def bind_internal_events(self):
        # 當點擊選擇資料夾按鈕時開啟資料集目錄選擇對話框。
        self.folder_btn.clicked.connect(self.select_folder)
        # 當點擊選擇類別檔按鈕時開啟類別定義檔選擇對話框。
        self.classes_btn.clicked.connect(self.select_classes)
        self.mode.currentIndexChanged.connect(self.sync_source)
        self.folder_edit.textChanged.connect(self.sync_source)

    # 自動帶入目前模式對應的類別檔案。
    def sync_source(self):
        from pathlib import Path

        raw = self.mode.currentData() == "raw"
        self.split_combo.setEnabled(raw)
        self.classes_btn.setEnabled(raw)
        self.classes_edit.setReadOnly(not raw)
        self.prepare_btn.setText("只準備資料集" if raw else "檢查已切分資料")
        folder = self.folder_edit.text().strip()
        relative = "data.yaml" if raw else "preform_det/data.yaml"
        self.classes_edit.setText(str(Path(folder) / relative) if folder else "")

    # 定義開啟目錄選擇對話框並將選取的資料集資料夾路徑填入輸入框的方法。
    def select_folder(self):
        # 彈出系統資料夾選擇視窗讓使用者選取包含影像與標註的資料夾。
        path = QFileDialog.getExistingDirectory(self, "選擇資料集根目錄")
        # 若使用者確實選取目錄且路徑非空則更新資料集路徑輸入框文字。
        if path:
            self.folder_edit.setText(path)

    # 定義開啟檔案選擇對話框並將選取的類別名稱定義檔路徑填入輸入框的方法。
    def select_classes(self):
        # 彈出系統檔案開啟視窗限制篩選副檔名為 YAML 或純文字的類別檔。
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇類別名稱檔", "", "類別檔 (*.yaml *.yml *.txt)"
        )
        # 若使用者確實選取檔案且路徑非空則更新類別檔路徑輸入框文字。
        if path:
            self.classes_edit.setText(path)

    # 定義收集資料集路徑、類別來源、拆分比例與訓練回合數並整理為字典的方法。
    def get_config(self):
        # 回傳包含資料集根目錄、類別檔案路徑、拆分比例元組與訓練次數的設定字典。
        return {
            # 取得資料集目錄路徑字串並去除前後空白字元。
            "mode": self.mode.currentData(),
            "dataset_dir": self.folder_edit.text().strip(),
            # 取得類別定義檔路徑字串並去除前後空白字元。
            "classes_path": self.classes_edit.text().strip(),
            # 取得目前所選拆分比例選項對應的比例元組。
            "split_ratio": self.split_combo.currentData(),
            # 取得設定的獨立重複訓練回合整數值。
            "runs": self.runs_spin.value(),
        }

    # 定義由外部同步設定資料集資料夾與類別定義檔路徑字串的方法。
    def set_dataset_source(self, folder, classes_path=""):
        # 將傳入的資料集資料夾路徑轉換為字串並填入輸入框。
        self.folder_edit.setText(str(folder))
        # 將傳入的類別定義檔路徑轉換為字串並填入輸入框。
        if classes_path:
            self.classes_edit.setText(str(classes_path))

    # 定義根據訓練任務是否正在執行來鎖定或解鎖整個資料集設定面板的方法。
    def set_running_state(self, is_running):
        # 當訓練正在執行時停用整個資料集與拆分面板以防止修改輸入來源。
        self.setEnabled(not is_running)