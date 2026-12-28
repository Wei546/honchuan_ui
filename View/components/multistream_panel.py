# 從 PyQt5.QtWidgets 模組匯入群組框、文字標籤、按鈕、網格排版、核取方塊與下拉選單元件。
from PyQt5.QtWidgets import (
    # 匯入具有標題外框的群組容器元件。
    QGroupBox,
    # 匯入用於顯示靜態文字說明的標籤元件。
    QLabel,
    # 匯入可點擊觸發操作事件的按鈕元件。
    QPushButton,
    # 匯入以行列網格方式排列控制項的版面配置器。
    QGridLayout,
    # 匯入提供勾選狀態切換的核取方塊元件。
    QCheckBox,
    # 匯入提供多項選擇的下拉式選單元件。
    QComboBox
)


# 定義提供三路特徵流選擇、融合方式設定與執行控制按鈕的群組面板元件類別。
class MultiStreamPanel(QGroupBox):
    # 類別文件字串說明三流特徵擷取面板的介面職責與不涉及的底層運算。
    """
    三流 CNN 特徵擷取面板。

    職責：
1. 提供三流功能選項
2. 提供特徵擷取按鈕
3. 提供特徵視覺化與融合按鈕
4. 顯示三流狀態

    不負責：
1. PyTorch 模型初始化
2. VGG16 / GoogLeNet 推論
3. Sobel 計算
4. Wavelet fusion
    """

    # 定義初始化方法並設定群組外框標題、建立控制項與配置網格版面。
    def __init__(self):
        # 呼叫父類別建構子並設定群組框標題文字。
        super().__init__("Multi-Stream CNN 特徵擷取")

        # 實例化各特徵流核取方塊、融合下拉選單、操作按鈕與狀態標籤。
        self.create_widgets()
        # 使用網格版面配置器排列面板中的所有介面控制項。
        self.build_layout()

    # 定義建立三路特徵勾選框、融合方法選單、執行按鈕與狀態顯示標籤的方法。
    def create_widgets(self):
        # 建立控制是否啟用第一流彩色 VGG16 特徵擷取的核取方塊。
        self.stream1_check = QCheckBox("第一流：RGB + VGG16")
        # 建立控制是否啟用第二流彩色 GoogLeNet 特徵擷取的核取方塊。
        self.stream2_check = QCheckBox("第二流：RGB + GoogLeNet")
        # 建立控制是否啟用第三流梯度 VGG16 特徵擷取的核取方塊。
        self.stream3_check = QCheckBox("第三流：Gradient + VGG16")

        # 設定第一流核取方塊預設為勾選狀態。
        self.stream1_check.setChecked(True)
        # 設定第二流核取方塊預設為未勾選狀態。
        self.stream2_check.setChecked(False)
        # 設定第三流核取方塊預設為未勾選狀態。
        self.stream3_check.setChecked(False)

        # 建立用於選擇三流特徵融合演算法的下拉式選單元件。
        self.fusion_method_combo = QComboBox()
        # 將不融合與四種特徵融合演算法名稱加入下拉選單項目中。
        self.fusion_method_combo.addItems([
            "None",
            "Sum Fusion",
            "Mean Fusion",
            "Max Fusion",
            "Wavelet Fusion"
        ])

        # 建立觸發開始特徵擷取流程的操作按鈕。
        self.extract_feature_btn = QPushButton("開始特徵擷取")
        # 建立觸發開啟或更新特徵圖視覺化顯示的操作按鈕。
        self.visualize_feature_btn = QPushButton("特徵圖視覺化")
        # 建立觸發執行三流特徵融合運算的操作按鈕。
        self.fusion_btn = QPushButton("執行特徵融合")

        # 在尚未擷取任何特徵前預設將特徵圖視覺化按鈕設為停用狀態。
        self.visualize_feature_btn.setEnabled(False)
        # 在尚未選擇融合方法前預設將執行特徵融合按鈕設為停用狀態。
        self.fusion_btn.setEnabled(False)

        # 建立顯示目前三流特徵處理進度與狀態的文字標籤元件。
        self.stream_status_label = QLabel("三流狀態：尚未執行")

    # 定義使用二維網格版面配置器依序排列選項、選單、按鈕與狀態標籤的方法。
    def build_layout(self):
        # 建立二維網格版面配置器實例。
        grid = QGridLayout()

        # 初始化目前排列的網格列索引為 0。
        row = 0
        # 在第 0 列加入橫跨兩欄的選擇特徵流標題標籤。
        grid.addWidget(QLabel("選擇特徵流"), row, 0, 1, 2)

        # 將網格列索引遞增至第 1 列。
        row += 1
        # 在第 1 列加入橫跨兩欄的第一流核取方塊。
        grid.addWidget(self.stream1_check, row, 0, 1, 2)

        # 將網格列索引遞增至第 2 列。
        row += 1
        # 在第 2 列加入橫跨兩欄的第二流核取方塊。
        grid.addWidget(self.stream2_check, row, 0, 1, 2)

        # 將網格列索引遞增至第 3 列。
        row += 1
        # 在第 3 列加入橫跨兩欄的第三流核取方塊。
        grid.addWidget(self.stream3_check, row, 0, 1, 2)

        # 將網格列索引遞增至第 4 列。
        row += 1
        # 在第 4 列第 0 欄加入融合方法標題標籤。
        grid.addWidget(QLabel("融合方法"), row, 0)
        # 在第 4 列第 1 欄加入融合方法下拉式選單。
        grid.addWidget(self.fusion_method_combo, row, 1)

        # 將網格列索引遞增至第 5 列。
        row += 1
        # 在第 5 列加入橫跨兩欄的開始特徵擷取按鈕。
        grid.addWidget(self.extract_feature_btn, row, 0, 1, 2)

        # 將網格列索引遞增至第 6 列。
        row += 1
        # 在第 6 列第 0 欄加入特徵圖視覺化按鈕。
        grid.addWidget(self.visualize_feature_btn, row, 0)
        # 在第 6 列第 1 欄加入執行特徵融合按鈕。
        grid.addWidget(self.fusion_btn, row, 1)

        # 將網格列索引遞增至第 7 列。
        row += 1
        # 在第 7 列加入橫跨兩欄的三流狀態顯示標籤。
        grid.addWidget(self.stream_status_label, row, 0, 1, 2)

        # 將組裝完成的網格版面配置套用至當前群組框面板。
        self.setLayout(grid)

    # 定義讀取三個特徵流核取方塊勾選狀態並回傳布林字典的方法。
    def get_selected_streams(self):
        # 回傳包含三路特徵流識別鍵與對應是否勾選布林值的字典。
        return {
            # 取得第一流彩色 VGG16 核取方塊的勾選狀態。
            "rgb_vgg16": self.stream1_check.isChecked(),
            # 取得第二流彩色 GoogLeNet 核取方塊的勾選狀態。
            "rgb_googlenet": self.stream2_check.isChecked(),
            # 取得第三流梯度 VGG16 核取方塊的勾選狀態。
            "gradient_vgg16": self.stream3_check.isChecked()
        }

    # 定義讀取並回傳目前融合方法下拉選單所選文字的方法。
    def get_fusion_method(self):
        # 取得下拉選單目前選取項目的顯示文字字串並回傳。
        return self.fusion_method_combo.currentText()

    # 定義更新面板底部三流狀態顯示標籤文字的方法。
    def update_stream_status(self, text):
        # 在傳入狀態文字前加上三流狀態前綴並更新標籤內容。
        self.stream_status_label.setText(f"三流狀態：{text}")

    # 定義根據特徵張量是否已準備就緒來啟用或停用視覺化與融合按鈕的方法。
    def set_feature_ready(self, ready):
        # 根據就緒狀態布林值設定特徵圖視覺化按鈕的可用性。
        self.visualize_feature_btn.setEnabled(ready)
        # 根據就緒狀態布林值設定執行特徵融合按鈕的可用性。
        self.fusion_btn.setEnabled(ready)

    # 定義根據任務是否正在執行來鎖定或解鎖擷取按鈕與參數選項的方法。
    def set_running_state(self, is_running):
        # 僅在非執行狀態下啟用開始特徵擷取按鈕。
        self.extract_feature_btn.setEnabled(not is_running)
        # 僅在非執行狀態下允許切換第一流核取方塊。
        self.stream1_check.setEnabled(not is_running)
        # 僅在非執行狀態下允許切換第二流核取方塊。
        self.stream2_check.setEnabled(not is_running)
        # 僅在非執行狀態下允許切換第三流核取方塊。
        self.stream3_check.setEnabled(not is_running)
        # 僅在非執行狀態下允許變更融合方法下拉選單選項。
        self.fusion_method_combo.setEnabled(not is_running)