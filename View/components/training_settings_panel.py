# 從 PyQt5.QtWidgets 模組匯入群組框、表單版面配置、下拉選單、整數微調框與核取方塊元件。
from PyQt5.QtWidgets import (
    QGroupBox, QFormLayout, QComboBox, QSpinBox, QCheckBox,
)
# 使用 Qt 的提示文字角色顯示權重路徑。
from PyQt5.QtCore import Qt
# 匯入分類與偵測共用的本機模型對照表。
from Model.pretrained_weights import CLS_WEIGHTS, DET_WEIGHTS, PRETRAINED_DIR


# 定義提供模型選擇、訓練超參數與運算裝置設定的群組面板介面類別。
class TrainingSettingsPanel(QGroupBox):
    # 類別文件字串說明此面板專注於純介面參數設定而不匯入深度學習套件。
    """UI configuration, without importing torch or ultralytics."""

    # 定義初始化方法並建立訓練參數欄位、配置表單版面及連接選項事件。
    def __init__(self):
        # 呼叫父類別建構子並設定群組外框標題為訓練參數。
        super().__init__("訓練參數")
        # 實例化各項訓練超參數所需的下拉選單、微調框與核取方塊元件。
        self.create_widgets()
        # 使用表單版面配置器將參數標籤與輸入元件成對排列。
        self.build_layout()
        # 綁定面板內部控制項的互動連動事件信號。
        self.bind_internal_events()

    # 定義建立各訓練參數輸入元件並設定預設值、數值範圍與提示說明的方法。
    def create_widgets(self):
        # 建立獨立的分類模型選單。
        self.cls_model_combo = QComboBox()
        # 建立獨立的偵測模型選單。
        self.model_combo = QComboBox()
        # 從本機權重對照表建立兩個選單。
        for combo, options in ((self.cls_model_combo, CLS_WEIGHTS), (self.model_combo, DET_WEIGHTS)):
            # 依照設定順序加入各階段支援的模型。
            for label, filename in options.items():
                # 將顯示名稱和實際檔名分開儲存。
                combo.addItem(label, filename)
                # 在選項提示中顯示本機權重完整路徑。
                combo.setItemData(combo.count() - 1, str(PRETRAINED_DIR / filename), Qt.ToolTipRole)
        # 建立分類影像尺寸輸入欄位。
        self.cls_size = QSpinBox()
        # 限制分類影像邊長為 32 至 8192 像素。
        self.cls_size.setRange(32, 8192)
        # 每次調整分類尺寸時增減 32 像素。
        self.cls_size.setSingleStep(32)
        # 將分類影像的預設邊長設為 640 像素。
        self.cls_size.setValue(640)
        # 建立控制訓練資料增強的核取方塊。
        self.augmentation_check = QCheckBox("啟用訓練資料增強")
        # 設定資料增強核取方塊預設為勾選啟用狀態。
        self.augmentation_check.setChecked(True)
        # 設定資料增強核取方塊的滑鼠懸停說明提示文字。
        self.augmentation_check.setToolTip("切換隨機資料增強；必要的尺寸與數值轉換仍保留。")
        # 建立用於設定訓練總迭代週期數的整數微調框。
        self.epochs_spin = QSpinBox()
        # 設定訓練週期數允許輸入的最小值為 1 且最大值為 100000。
        self.epochs_spin.setRange(1, 100000)
        # 設定訓練週期數的預設初始值為 100。
        self.epochs_spin.setValue(100)
        # 建立用於選擇模型訓練權重更新優化器的下拉選單。
        self.optimizer_combo = QComboBox()
        # 將支援的四種優化器選項加入下拉選單中。
        self.optimizer_combo.addItems(["auto", "SGD", "Adam", "AdamW"])
        # 建立控制是否開啟早停機制的核取方塊元件。
        self.patience_check = QCheckBox("啟用提早停止")
        # 設定提早停止核取方塊預設為勾選啟用狀態。
        self.patience_check.setChecked(True)
        # 建立用於設定早停機制容忍無改善週期數的整數微調框。
        self.patience_spin = QSpinBox()
        # 設定耐心週期數允許輸入的最小值為 1 且最大值為 100000。
        self.patience_spin.setRange(1, 100000)
        # 設定耐心週期數的預設初始值為 50。
        self.patience_spin.setValue(50)
        # 建立用於設定每次迭代訓練批次大小的整數微調框。
        self.batch_spin = QSpinBox()
        # 設定批次大小允許輸入的最小值為 1 且最大值為 4096。
        self.batch_spin.setRange(1, 4096)
        # 設定批次大小的預設初始值為 16。
        self.batch_spin.setValue(16)
        # 建立用於設定模型輸入影像解析度邊長的整數微調框。
        self.imgsz_spin = QSpinBox()
        # 設定影像解析度允許輸入的最小值為 32 且最大值為 8192。
        self.imgsz_spin.setRange(32, 8192)
        # 設定每次微調影像大小時的增減步幅為 32 像素。
        self.imgsz_spin.setSingleStep(32)
        # 設定輸入影像解析度的預設初始值為 640 像素。
        self.imgsz_spin.setValue(640)
        # 建立用於選擇硬體運算裝置的下拉選單元件。
        self.device_combo = QComboBox()
        # 新增顯示名稱為自動選擇且內部數據為 None 的預設選項。
        self.device_combo.addItem("自動選擇", None)
        # 新增顯示名稱為 CPU 且內部數據為字串 cpu 的選項。
        self.device_combo.addItem("CPU", "cpu")

    # 定義建立表單版面配置器並將所有參數名稱與輸入控制項成列加入的方法。
    def build_layout(self):
        # 為當前面板實例化表單版面配置器。
        layout = QFormLayout(self)
        # 設定當視窗寬度不足時自動將過長的表單列換行顯示。
        layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        # 依序走訪每一組參數名稱標籤與對應的輸入控制項元組。
        for label, widget in [
            # 先顯示第一階段的分類模型選單。
            ("YOLO-cls 模型", self.cls_model_combo),
            # 在分類模型下方顯示分類影像尺寸。
            ("YOLO-cls 尺寸", self.cls_size),
            # 接著顯示第二階段的偵測模型選單。
            ("YOLO-det 模型", self.model_combo),
            # 在偵測模型下方顯示偵測影像尺寸。
            ("YOLO-det 尺寸", self.imgsz_spin),
            ("資料增強", self.augmentation_check),
            ("Epochs", self.epochs_spin),
            ("優化器", self.optimizer_combo),
            ("Early stopping", self.patience_check),
            ("Patience (epochs)", self.patience_spin),
            ("Batch size", self.batch_spin),
            ("運算裝置", self.device_combo),
        ]:
            # 將一對標題標籤與輸入元件新增為表單中的一列。
            layout.addRow(label, widget)

    # 定義連接提早停止核取方塊狀態切換信號至耐心週期數微調框啟用狀態的方法。
    def bind_internal_events(self):
        # 當勾選或取消提早停止核取方塊時同步啟用或停用耐心週期數輸入框。
        self.patience_check.toggled.connect(self.patience_spin.setEnabled)

    # 定義根據偵測到的可用 CUDA 裝置更新下拉選單並盡量保留原選項的方法。
    def set_available_devices(self, devices):
        # 方法文件字串說明外部控制器會傳入包含顯示標籤與裝置編號的元組清單。
        """Controller supplies detected CUDA pairs, e.g. [('CUDA 0', 0)]."""
        # 備份目前下拉選單中所選取項目的內部裝置識別資料。
        previous = self.device_combo.currentData()
        # 清空裝置下拉選單中的所有現有項目。
        self.device_combo.clear()
        # 重新加入預設的自動選擇選項。
        self.device_combo.addItem("自動選擇", None)
        # 重新加入使用中央處理器的 CPU 選項。
        self.device_combo.addItem("CPU", "cpu")
        # 依序走訪傳入的可用 GPU 裝置標籤與編號並加入選單。
        for label, device_id in devices:
            # 將裝置顯示名稱與對應的整數識別碼加入下拉選單。
            self.device_combo.addItem(str(label), device_id)
        # 在更新後的選單中尋找先前記錄的裝置識別資料索引位置。
        index = self.device_combo.findData(previous)
        # 若找到原選項則恢復選取否則預設選取第一項自動選擇。
        self.device_combo.setCurrentIndex(max(0, index))

    # 定義收集面板所有訓練超參數設定並整理為字典格式的方法。
    def get_config(self):
        # 回傳包含模型、資料增強、訓練週期、優化器、早停與硬體裝置的設定字典。
        return {
            # 取得偵測選項所對應的權重檔名。
            "model": self.model_combo.currentData(),
            # 取得分類選項所對應的權重檔名。
            "cls_model": self.cls_model_combo.currentData(),
            # 讀取分類訓練與預測共用的影像尺寸。
            "cls_size": self.cls_size.value(),
            # 取得是否啟用訓練資料增強的布林值。
            "augmentation_enabled": self.augmentation_check.isChecked(),
            # 取得設定的訓練總迭代週期整數值。
            "epochs": self.epochs_spin.value(),
            # 取得所選優化器名稱字串。
            "optimizer": self.optimizer_combo.currentText(),
            # 若勾選提早停止則回傳設定的耐心週期數否則回傳 0。
            "patience": self.patience_spin.value() if self.patience_check.isChecked() else 0,
            # 取得設定的訓練批次大小整數值。
            "batch": self.batch_spin.value(),
            # 取得設定的輸入影像尺寸像素整數值。
            "imgsz": self.imgsz_spin.value(),
            # 取得所選運算裝置對應的內部識別資料。
            "device": self.device_combo.currentData(),
        }

    # 定義根據訓練任務是否正在執行來鎖定或解鎖整個設定面板的方法。
    def set_running_state(self, is_running):
        # 當正在執行訓練時停用整個參數設定面板以防止修改參數。
        self.setEnabled(not is_running)