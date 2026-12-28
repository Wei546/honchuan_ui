# 匯入標準函式庫 csv 模組用於產生與寫入量化評估指標的 CSV 報表檔案。
import csv

# 從 Model.validation_model 模組匯入模型路徑字典、瑕疵類別名稱、指標名稱與指標計算函式。
from Model.validation_model import MODEL_PATHS, NAMES, METRICS, calculate_metrics

# 從 PyQt5.QtCore 模組匯入 Qt 列舉常數用於設定純文字顯示格式與分隔方向。
from PyQt5.QtCore import Qt
# 從 PyQt5.QtWidgets 模組匯入檔案對話框、版面配置、標籤、進度條、按鈕、分隔器與基礎視窗元件。
from PyQt5.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSplitter,
    QVBoxLayout, QWidget,
)
# 從 View.components.validation_panels 模組匯入矩陣繪圖函式與三個驗證功能面板元件。
from View.components.validation_panels import (
    matrix_image, ConfusionMatrixPanel, ValidationImagesPanel, ValidationModelsPanel,
)


# 定義整合圖片清單、模型設定與混淆矩陣結果面板的批次驗證主視圖元件類別。
class ValidateView(QWidget):
    # 定義初始化方法並建立所有介面元件、排版配置與內部互動事件連接。
    def __init__(self):
        # 呼叫父類別建構子完成 QWidget 初始化。
        super().__init__()
        # 建立顯示與選擇驗證圖片及標註清單的左側上方面板元件。
        self.images = ValidationImagesPanel()
        # 建立顯示與選擇三階段驗證模型設定的左側下方面板元件。
        self.models = ValidationModelsPanel()
        # 建立顯示混淆矩陣、評估指標與匯出按鈕的右側結果面板元件。
        self.results = ConfusionMatrixPanel()
        # 建立用於顯示目前驗證狀態與操作提示的文字標籤元件。
        self.status = QLabel()
        # 強制狀態標籤以純文字格式顯示以免路徑或錯誤訊息被解析為 HTML。
        self.status.setTextFormat(Qt.PlainText)
        # 啟用狀態標籤的自動換行功能以完整顯示較長的錯誤訊息。
        self.status.setWordWrap(True)
        # 建立顯示整體批次驗證進度的進度條元件。
        self.progress = QProgressBar()
        # 建立觸發開始批次驗證任務的操作按鈕。
        self.start = QPushButton("開始批次驗證")
        # 建立觸發中止目前批次驗證任務的操作按鈕。
        self.stop = QPushButton("停止")
        # 建立容納左側圖片與模型設定面板的容器元件。
        inputs = QWidget()
        # 為左側輸入區容器建立垂直版面配置器。
        left = QVBoxLayout(inputs)
        # 將圖片清單面板加入左側配置並設定較高的垂直延展權重。
        left.addWidget(self.images, 1)
        # 將模型設定面板加入左側配置並放置於圖片清單下方。
        left.addWidget(self.models)
        # 建立預設為水平左右排列的可拖曳分隔器容器。
        self.splitter = QSplitter(Qt.Horizontal)
        # 將左側輸入設定區加入分隔器左側。
        self.splitter.addWidget(inputs)
        # 將右側混淆矩陣結果面板加入分隔器右側。
        self.splitter.addWidget(self.results)
        # 禁止使用者拖曳分隔線將任一側面板完全摺疊隱藏。
        self.splitter.setChildrenCollapsible(False)
        # 設定分隔器左右兩側子面板的初始寬度像素比例。
        self.splitter.setSizes([600, 700])
        # 建立放置進度條與開始及停止按鈕的底部水平版面配置器。
        actions = QHBoxLayout()
        # 將進度條加入底部水平配置並設定自動填滿剩餘寬度。
        actions.addWidget(self.progress, 1)
        # 將開始批次驗證按鈕加入底部水平配置。
        actions.addWidget(self.start)
        # 將停止按鈕加入底部水平配置。
        actions.addWidget(self.stop)
        # 為整個驗證主視圖建立垂直方向的主版面配置器。
        layout = QVBoxLayout(self)
        # 將主分隔器加入視圖並設定占據主要垂直空間。
        layout.addWidget(self.splitter, 1)
        # 將狀態顯示標籤加入視圖並放置於分隔器下方。
        layout.addWidget(self.status)
        # 將底部進度條與按鈕操作列加入主視圖版面配置。
        layout.addLayout(actions)
        # 初始化儲存各模型混淆矩陣驗證報告的字典。
        self.reports = {}
        # 當驗證圖片或標註清單變更時自動重設畫面上的舊有驗證結果。
        self.images.changed.connect(self.reset)
        # 當切換右側結果分頁時同步更新顯示對應模型的矩陣與表格預測結果。
        self.results.tabs.currentChanged.connect(self.display_report)
        # 將下載量化指標按鈕點擊信號連接至匯出 CSV 報表方法。
        self.results.export.clicked.connect(self.export_metrics)
        # 將下載混淆矩陣按鈕點擊信號連接至匯出 PNG 圖片方法。
        self.results.png.clicked.connect(self.export_matrix)
        # 呼叫重設方法初始化進度條、預測紀錄與初始狀態提示文字。
        self.reset()
        # 將頁面初始化為非執行中可操作的待機狀態。
        self.set_running(False)

    # 定義覆寫視窗尺寸變更事件以在視窗寬度小於 950 像素時改為上下排列的方法。
    def resizeEvent(self, event):
        # 呼叫父類別的視窗大小變更事件處理方法。
        super().resizeEvent(event)
        # 若頁面寬度不足 950 像素則將分隔器切換為垂直上下排列否則維持水平左右排列。
        self.splitter.setOrientation(Qt.Vertical if self.width() < 950 else Qt.Horizontal)

    # 定義根據是否正在執行驗證來鎖定或解鎖輸入控制項與操作按鈕的方法。
    def set_running(self, running):
        # 在驗證執行期間停用圖片清單操作以避免中途變更樣本順序。
        self.images.setEnabled(not running)
        # 在驗證執行期間停用模型面板操作以防止修改設定。
        self.models.setEnabled(not running)
        # 僅在驗證執行期間啟用停止按鈕。
        self.stop.setEnabled(running)
        # 僅在非執行中且已載入有效圖片樣本時啟用開始批次驗證按鈕。
        self.start.setEnabled(not running and bool(self.images.samples))

    # 定義清空三階段舊有驗證報告、逐張預測紀錄並重設進度條與狀態提示的方法。
    def reset(self):
        # 清空已保存的各模型混淆矩陣報告字典。
        self.reports.clear()
        # 為每個驗證模型重新初始化空的逐張預測結果串列。
        self.predictions = [[] for source in MODEL_PATHS]
        # 重設右側混淆矩陣與評估指標顯示面板內容。
        self.results.reset()
        # 將右側結果分頁切換回第一個模型分頁。
        self.results.tabs.setCurrentIndex(0)
        # 取得目前載入的驗證樣本總張數。
        count = len(self.images.samples)
        # 設定進度條的最大值為樣本數乘以模型階段數且至少為 1。
        self.progress.setRange(0, max(1, count * len(MODEL_PATHS)))
        # 將進度條目前數值歸零。
        self.progress.setValue(0)
        # 根據是否存在有效驗證樣本決定開始按鈕是否可用。
        self.start.setEnabled(bool(count))
        # 若已載入驗證樣本則顯示三種模型的驗證規則說明。
        if count:
            self.status.setText("cls、SVM 依標記框分類，det 使用原圖驗證（IoU ≥ 0.5）。")
        # 若尚未載入有效樣本則顯示錯誤訊息或引導選擇資料夾的提示。
        else:
            self.status.setText(self.images.error or "請選擇 images 與 labels 資料夾。")

    # 定義即時接收背景工作發送的單張圖片預測結果並更新表格與進度條的方法。
    def show_prediction(self, step, row, label):
        # 將該階段該列圖片的預測類別字串加入對應階段的預測清單中。
        self.predictions[step].append(label)
        # 自動將右側結果分頁切換至目前正在驗證的模型階段分頁。
        self.results.tabs.setCurrentIndex(step)
        # 在左側圖片清單表格的指定列更新顯示該圖片的預測類別文字。
        self.images.set_prediction(row, label)
        # 根據目前階段與已處理列數計算並更新整體進度條數值。
        self.progress.setValue(step * len(self.images.samples) + row + 1)

    # 定義在三階段驗證全部完成後保存完整報告並刷新第一個模型分頁顯示的方法。
    def show_reports(self, reports):
        # 儲存包含三個驗證模型混淆矩陣結果的字典。
        self.reports = reports
        # 將右側結果分頁切換回第一個模型分頁。
        self.results.tabs.setCurrentIndex(0)
        # 呼叫顯示報告方法渲染第一個模型的混淆矩陣、指標與表格預測。
        self.display_report(0)
        # 更新狀態列文字通知三個模型皆已驗證完成並可下載整合報表。
        self.status.setText("三個模型皆已驗證完成。兩種下載格式都包含三個模型的結果。")

    # 定義根據選取的模型分頁索引同步顯示對應混淆矩陣與圖片預測結果的方法。
    def display_report(self, step):
        # 先清除左側圖片表格第三欄中的所有舊有預測結果儲存格項目。
        for row in range(len(self.images.samples)):
            self.images.table.takeItem(row, 2)
        # 若尚未產生任何驗證報告則直接返回不進行渲染。
        if not self.reports:
            return
        # 取得目前選取分頁的標題名稱作為模型來源識別鍵。
        source = self.results.tabs.tabText(step)
        # 從報告字典取出該模型的預測欄位名稱與混淆矩陣二維數據。
        columns, matrix = self.reports[source]
        # 計算該模型的各項評估指標並交由右側結果面板顯示矩陣與指標表。
        self.results.display(source, columns, matrix, calculate_metrics(matrix))
        # 將該模型對每張圖片的歷史預測結果重新填入左側圖片清單表格中。
        for row, label in enumerate(self.predictions[step]):
            self.images.set_prediction(row, label)

    # 定義開啟儲存檔案對話框並將三個模型的混淆矩陣匯出為 PNG 圖片的方法。
    def export_matrix(self):
        # 彈出儲存檔案對話框讓使用者選擇混淆矩陣 PNG 圖片的輸出路徑。
        path, _ = QFileDialog.getSaveFileName(self, "下載混淆矩陣", "confusion_matrices.png", "PNG (*.png)")
        # 若使用者取消儲存對話框導致路徑為空則直接返回。
        if not path:
            return
        # 若使用者輸入的檔名未包含 .png 副檔名則自動補齊。
        if not path.lower().endswith(".png"):
            path += ".png"
        # 繪製整合三模型混淆矩陣的圖片並嘗試儲存為 PNG 檔案。
        if matrix_image(self.reports).save(path, "PNG"):
            # 若圖片儲存成功則在狀態列顯示匯出完成的檔案路徑。
            self.status.setText(f"已匯出至 {path}")
        # 若圖片儲存失敗則在狀態列提示檢查路徑或寫入權限。
        else:
            self.status.setText(f"圖片儲存失敗，請確認路徑及寫入權限：{path}")

    # 定義開啟儲存檔案對話框並將所有模型的類別與平均量化指標匯出為 CSV 的方法。
    def export_metrics(self):
        # 彈出儲存檔案對話框讓使用者選擇量化指標 CSV 報表的輸出路徑。
        path, _ = QFileDialog.getSaveFileName(self, "下載量化指標", "metrics.csv", "CSV (*.csv)")
        # 若使用者取消儲存對話框導致路徑為空則直接返回。
        if not path:
            return
        # 若使用者輸入的檔名未包含 .csv 副檔名則自動補齊。
        if not path.lower().endswith(".csv"):
            path += ".csv"
        # 嘗試建立 CSV 檔案並寫入所有模型的評估指標百分比數據。
        try:
            # 以包含 BOM 的 UTF-8 編碼開啟檔案以便 Excel 正確開啟中文內容。
            with open(path, "w", encoding="utf-8-sig", newline="") as output:
                # 建立 CSV 寫入器實例。
                writer = csv.writer(output)
                # 寫入包含模型來源、類別與四項指標名稱的標題列。
                writer.writerow(["模型來源", "類別", *METRICS])
                # 依序走訪報告字典中的每一個驗證模型與其混淆矩陣。
                for source, (_, matrix) in self.reports.items():
                    # 根據該模型的混淆矩陣計算四個瑕疵類別與宏平均指標。
                    scores = calculate_metrics(matrix)
                    # 將四個瑕疵名稱與平均標籤配對對應指標並逐列寫入 CSV。
                    for label, row in zip([*NAMES, "平均"], scores):
                        # 將各項指標格式化為保留兩位小數的百分比字串後寫入資料列。
                        writer.writerow([source, label, *[f"{value:.2%}" for value in row]])
            # 在狀態列顯示 CSV 報表成功匯出的檔案路徑。
            self.status.setText(f"已匯出至 {path}")
        # 若寫入檔案時發生作業系統或權限錯誤則在狀態列顯示失敗原因。
        except OSError as exc:
            self.status.setText(f"匯出失敗：{exc}")