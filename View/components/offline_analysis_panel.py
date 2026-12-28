from PyQt5.QtWidgets import (
    QGroupBox,
    QLabel,
    QPushButton,
    QGridLayout,
    QLineEdit,
    QFileDialog
)


# 提供離線分析所需的影像與資料夾選擇功能。
class OfflineAnalysisPanel(QGroupBox):
    """
    離線瑕疵分析面板。

    職責：
    1. 選擇影像資料夾
    2. 上傳單張圖片
    3. 提供 Sobel 分析按鈕
    4. 提供匯出 CSV 按鈕

    不負責：
    1. Sobel 計算
    2. 梯度分析
    3. CSV 寫入
    4. 模型推論
    """

    # 建立輸入欄位並連接檔案選擇操作。
    def __init__(self):
        super().__init__("離線分析瑕疵")

        self.selected_image_path = ""

        self.create_widgets()
        self.build_layout()
        self.bind_internal_events()

    # 建立路徑欄位與瀏覽按鈕。
    def create_widgets(self):
        self.input_folder_edit = QLineEdit()
        self.input_folder_edit.setPlaceholderText("請選擇影像資料夾")
        self.input_folder_edit.setReadOnly(True)

        self.select_folder_btn = QPushButton("選擇資料夾")
        self.upload_image_btn = QPushButton("上傳圖片")
        self.sobel_btn = QPushButton("Sobel 分析")
        self.export_csv_btn = QPushButton("匯出 CSV")

        self.export_csv_btn.setEnabled(False)

    # 以格線排列輸入路徑、影像選擇與分析按鈕。
    def build_layout(self):
        grid = QGridLayout()

        row = 0
        grid.addWidget(QLabel("影像資料夾"), row, 0)
        grid.addWidget(self.input_folder_edit, row, 1)

        row += 1
        grid.addWidget(self.select_folder_btn, row, 0)
        grid.addWidget(self.upload_image_btn, row, 1)

        row += 1
        grid.addWidget(self.sobel_btn, row, 0)
        grid.addWidget(self.export_csv_btn, row, 1)

        self.setLayout(grid)

    # 將瀏覽按鈕連接到對應的選擇視窗。
    def bind_internal_events(self):
        self.select_folder_btn.clicked.connect(self.select_folder)
        self.upload_image_btn.clicked.connect(self.select_image)

    # 選取資料夾並更新路徑欄位。
    def select_folder(self):
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "選擇影像資料夾",
            ""
        )

        if folder_path:
            self.input_folder_edit.setText(folder_path)

    # 選取單張影像並更新檔案路徑。
    def select_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "選擇影像檔案",
            "",
            "影像檔案 (*.jpg *.jpeg *.png *.bmp *.webp);;所有檔案 (*.*)"
        )

        if file_path:
            self.selected_image_path = file_path

    # 取得目前的資料夾路徑。
    def get_folder_path(self):
        return self.input_folder_edit.text().strip()

    # 取得目前的影像路徑。
    def get_image_path(self):
        return self.selected_image_path

    # 控制匯出按鈕是否可用。
    def set_export_enabled(self, enabled):
        self.export_csv_btn.setEnabled(enabled)