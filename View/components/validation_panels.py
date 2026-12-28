from pathlib import Path

from Model.validation_dataset import load_samples
from Model.validation_model import MODEL_PATHS, METRICS, NAMES, SOURCE, EXTRA

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QTabBar,
)


# 保留儲存格的選取功能，禁止使用者修改檔名與推論結果。
def readonly(text):
    item = QTableWidgetItem(text)
    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    return item


# 選擇 images 和 labels 資料夾後，依同名標記檔載入真實類別。
class ValidationImagesPanel(QGroupBox):
    changed = pyqtSignal()

    # 建立驗證資料路徑欄位與圖片清單。
    def __init__(self):
        super().__init__("1　瓶胚圖片與標記")
        layout = QVBoxLayout(self)
        self.folders = {}
        self.samples = []
        self.error = ""
        for key, title in (("images", "圖片 images"), ("labels", "標記 labels")):
            row = QHBoxLayout()
            field = QLineEdit()
            field.setReadOnly(True)
            field.setPlaceholderText(f"請選擇 {key} 資料夾")
            self.folders[key] = field
            button = QPushButton(title)
            button.clicked.connect(lambda _, name=key: self.choose(name))
            row.addWidget(field)
            row.addWidget(button)
            layout.addLayout(row)
        layout.addWidget(QLabel("標記編號　0 bubble　1 dust　2 scratch　3 specks"))
        actions = QHBoxLayout()
        self.count = QLabel("0 張")
        actions.addWidget(self.count)
        actions.addStretch()
        for title, handler in (("重新讀取", self.reload), ("清空", self.clear)):
            button = QPushButton(title)
            button.clicked.connect(handler)
            actions.addWidget(button)
        layout.addLayout(actions)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["圖片", "真實類別", "預測類別"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table)

    # 選擇資料集根目錄或其中一個標準資料夾時，自動帶入另一個資料夾。
    def choose(self, key):
        folder = QFileDialog.getExistingDirectory(self, f"選擇 {key} 或資料集根目錄")
        if not folder:
            return
        path = Path(folder)
        root = path.parent if path.name.lower() == key else path
        if all((root / name).is_dir() for name in self.folders):
            for name, field in self.folders.items():
                field.setText(str(root / name))
        else:
            self.folders[key].setText(folder)
        self.reload()

    # 清除先前的驗證資料顯示。
    def clear(self):
        for field in self.folders.values():
            field.clear()
        self.reload()

    # 切換資料夾或配對失敗時，清除前一批資料，避免匯出過期的結果。
    def reload(self):
        self.samples = []
        self.error = ""
        images = self.folders["images"].text()
        labels = self.folders["labels"].text()
        if images and labels:
            try:
                self.samples = load_samples(images, labels)
            except (OSError, ValueError) as exc:
                self.error = str(exc)
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.samples))
        for row, (path, annotations) in enumerate(self.samples):
            item = readonly(path.name)
            item.setToolTip(str(path))
            self.table.setItem(row, 0, item)
            text = "、".join(name for name, box in annotations) or "背景"
            self.table.setItem(row, 1, readonly(text))
        self.count.setText(f"{len(self.samples)} 張")
        self.changed.emit()

    # 將預測類別填入對應的圖片列。
    def set_prediction(self, row, label):
        item = readonly(label)
        item.setToolTip(label)
        self.table.setItem(row, 2, item)


# 下拉選單決定本次驗證的模型，三個檔案路徑僅供檢視。
class ValidationModelsPanel(QGroupBox):

    # 建立驗證模式選單與各模型的路徑欄位。
    def __init__(self):
        super().__init__("2　驗證模型")
        layout = QFormLayout(self)
        self.mode = QComboBox()
        self.mode.addItem(SOURCE)
        layout.addRow("模型來源", self.mode)
        self.fields = {}
        titles = {"yolo26-cls": "分類模型", "yolo26-det": "偵測模型", "SVM": "SVM 特徵檔案"}
        for source, path in MODEL_PATHS.items():
            field = QLineEdit(str(path))
            field.setReadOnly(True)
            field.setToolTip(str(path))
            field.setCursorPosition(len(field.text()))
            self.fields[source] = field
            layout.addRow(titles[source], field)



# 上方顯示混淆矩陣，下方顯示四種瑕疵的個別指標與平均值。
class ConfusionMatrixPanel(QGroupBox):
    # 建立模型分頁、混淆矩陣與指標表格。
    def __init__(self):
        super().__init__("3　結果")
        layout = QVBoxLayout(self)
        self.tabs = QTabBar()
        for source in MODEL_PATHS:
            self.tabs.addTab(source)
        layout.addWidget(self.tabs)
        self.summary = QLabel()
        self.table = QTableWidget()
        self.metrics = QTableWidget()
        for table in (self.table, self.metrics):
            table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            table.horizontalHeader().setMinimumSectionSize(82)
            table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.export = QPushButton("下載量化指標 CSV")
        self.png = QPushButton("下載混淆矩陣 PNG")
        layout.addWidget(self.summary)
        layout.addWidget(QLabel("混淆矩陣　｜　縱軸為真實類別，橫軸為預測類別"))
        layout.addWidget(self.table, 4)
        layout.addWidget(QLabel("分類指標　｜　各類別分別與其他類別比較"))
        layout.addWidget(self.metrics, 5)
        note = QLabel("平均為四類的算術平均。分母為零時以 0 計算。")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QHBoxLayout()
        buttons.addWidget(self.png)
        buttons.addWidget(self.export)
        layout.addLayout(buttons)
        self.reset()

    # 尚未驗證時保留表頭，空白儲存格表示尚無結果。
    def reset(self):
        self.summary.setText("開始驗證後將依序執行 cls、det、SVM")
        self.tabs.setEnabled(False)
        self.table.clearContents()
        self.table.setRowCount(len(NAMES))
        self.table.setColumnCount(len(NAMES))
        self.table.setVerticalHeaderLabels(NAMES)
        self.table.setHorizontalHeaderLabels(NAMES)
        self.metrics.clearContents()
        self.metrics.setRowCount(len(NAMES) + 1)
        self.metrics.setColumnCount(len(METRICS))
        self.metrics.setHorizontalHeaderLabels(METRICS)
        self.metrics.setVerticalHeaderLabels([*NAMES, "平均"])
        self.export.setEnabled(False)
        self.png.setEnabled(False)

    # 顯示指定模型的混淆矩陣與分類指標。
    def display(self, source, columns, matrix, scores):
        # 整體準確率以正確張數除以全部圖片張數，與下表的平均 Accuracy 分開呈現。
        total = sum(map(sum, matrix))
        self.tabs.setEnabled(True)
        correct = sum(row[i] for i, row in enumerate(matrix[:len(NAMES)]))
        rows = list(NAMES)
        if len(matrix) > len(NAMES):
            rows.append(EXTRA)
        self.table.setRowCount(len(rows))
        self.table.setVerticalHeaderLabels(rows)
        self.summary.setText(f"{source}　共 {total} 筆　正確 {correct} 筆　整體準確率 {correct / total:.2%}")
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                item = readonly(str(value))
                item.setTextAlignment(Qt.AlignCenter)
                # 對角線為正確分類，其餘非零計數為誤判或漏檢。
                if value:
                    item.setBackground(QColor("#bcebd9" if i == j and i < len(NAMES) else "#ffdcc1"))
                    item.setForeground(QColor("#152333"))
                self.table.setItem(i, j, item)

        for i, row in enumerate(scores):
            for j, value in enumerate(row):
                item = readonly(f"{value:.2%}")
                item.setTextAlignment(Qt.AlignCenter)
                if i == len(NAMES):
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.metrics.setItem(i, j, item)
        self.export.setEnabled(True)
        self.png.setEnabled(True)

# 直接從計數繪圖，匯出內容不受畫面大小、捲軸或目前分頁影響。
def matrix_image(reports):
    image = QImage(2700, 850, QImage.Format_RGB32)
    image.fill(QColor("#ffffff"))
    painter = QPainter(image)

    # 依指定字級與粗細在矩形區域內繪製文字。
    def draw(x, y, width, height, text, size, bold=False):
        font = QFont("Microsoft JhengHei")
        font.setPixelSize(size)
        font.setBold(bold)
        painter.setFont(font)
        painter.setPen(QColor("#163449"))
        painter.drawText(x, y, width, height, Qt.AlignCenter, str(text))

    draw(0, 20, 2700, 70, "瓶胚瑕疵混淆矩陣", 43, True)
    draw(0, 90, 2700, 52, "縱軸為真實類別　／　橫軸為預測類別　　綠色為正確分類，橘色為誤判、誤檢或漏檢", 27)
    for step, (source, (columns, matrix)) in enumerate(reports.items()):
        left = step * 900 + 30
        draw(left, 165, 840, 70, source, 35, True)
        rows = list(NAMES)
        if len(matrix) > len(NAMES):
            rows.append(EXTRA)
        width = 690 // len(columns)
        for j, name in enumerate(columns):
            draw(left + 150 + j * width, 242, width, 65, name, 25, True)
        for i, row in enumerate(matrix):
            y = 310 + i * 96
            draw(left, y, 150, 92, rows[i], 25, True)
            for j, count in enumerate(row):
                x = left + 150 + j * width
                color = "#edf2f6"
                if count:
                    color = "#bcebd9" if i == j and i < len(NAMES) else "#ffdcc1"
                painter.fillRect(x, y, width - 4, 92, QColor(color))
                draw(x, y, width - 4, 92, count, 32, True)
    painter.end()
    return image
