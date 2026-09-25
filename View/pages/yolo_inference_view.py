# 引入 PyQt5 核心視窗元件模組
from PyQt5.QtWidgets import (
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
)

# 引入自定義的圖片顯示元件
from View.components.image_view import ImageView
# 引入自定義的 YOLO 控制面板元件
from View.components.yolo_panel import YOLOPanel
# 引入自定義的狀態顯示面板元件
from View.components.status_panel import StatusPanel
# 引入自定義的日誌紀錄面板元件
from View.components.log_panel import LogPanel


# 定義 YOLO 即時推論頁面類別，繼承自 QWidget
class YOLOInferenceView(QWidget):
    # YOLO 即時推論頁面。
    # 左側：即時相機／YOLO 標註影像。
    # 右側：YOLO 控制、狀態與檢測紀錄。

    # 類別初始化方法
    def __init__(self):
        # 呼叫父類別 QWidget 的初始化方法
        super().__init__()

        # 建立畫面所需的各項元件
        self.create_components()
        # 組裝並設定畫面的排版佈局
        self.build_layout()

    # 定義建立與實例化子元件的方法
    def create_components(self):
        # 實例化左側的影像顯示區域
        self.image_view = ImageView()
        # 實例化右側的 YOLO 控制面板
        self.yolo_panel = YOLOPanel()
        # 實例化右側的狀態顯示面板
        self.status_panel = StatusPanel()
        # 實例化右側的日誌與檢測紀錄面板
        self.log_panel = LogPanel()

    # 定義建構畫面排版佈局的方法
    def build_layout(self):
        # 建立主排版為水平佈局 (將畫面分為左右兩大塊)
        main_layout = QHBoxLayout()

        # 建立左側排版為垂直佈局
        left_layout = QVBoxLayout()
        # 建立右側排版為垂直佈局
        right_layout = QVBoxLayout()

        # 將影像顯示元件加入左側佈局
        left_layout.addWidget(
            self.image_view
        )

        # 將 YOLO 控制面板加入右側佈局
        right_layout.addWidget(
            self.yolo_panel
        )

        # 將狀態顯示面板加入右側佈局
        right_layout.addWidget(
            self.status_panel
        )

        # 建立並加入「檢測紀錄」文字標籤至右側佈局
        right_layout.addWidget(
            QLabel("檢測紀錄")
        )

        # 將日誌紀錄面板加入右側佈局，並設定 stretch=1 讓其佔滿下方剩餘空間
        right_layout.addWidget(
            self.log_panel,
            stretch=1,
        )

        # 將左側佈局加入主排版，並設定寬度比例為 4
        main_layout.addLayout(
            left_layout,
            stretch=4,
        )

        # 將右側佈局加入主排版，並設定寬度比例為 1
        main_layout.addLayout(
            right_layout,
            stretch=1,
        )

        # 將組裝好的主排版套用到此頁面 (QWidget)
        self.setLayout(
            main_layout
        )

    # 定義更新畫面影像的方法
    def show_frame(self, frame):
        # 呼叫影像元件的 show_frame 方法來顯示最新影格
        self.image_view.show_frame(
            frame
        )

    # 定義清除畫面影像的方法
    def clear_frame(self):
        # 呼叫影像元件的 clear 方法清空畫面
        self.image_view.clear()

    # 定義更新系統狀態文字的方法
    def update_status_text(self, text):
        # 更新狀態面板上的文字
        self.status_panel.update_status(
            text
        )

        # 同時將該狀態文字附加到日誌面板中保存
        self.log_panel.append(
            text
        )

    # 定義更新整體檢測結果的方法
    def update_result_text(self, result):
        # 更新狀態面板上的檢測結果
        self.status_panel.update_result(
            result
        )

        # 將結果物件解析並寫入日誌面板
        self.append_detection_log(
            result
        )

    # 定義解析並寫入單次檢測紀錄的方法
    def append_detection_log(self, result):
        # 從結果字典中安全地取出 detections 清單，若無則回傳空清單
        detections = result.get(
            "detections",
            [],
        )

        # 走訪清單中的每一個檢測目標
        for detection in detections:
            # 取得目標類別名稱，預設為 "-"
            name = detection.get(
                "name",
                "-",
            )

            # 取得該目標的信心分數，預設為 0
            confidence = detection.get(
                "confidence",
                0,
            )

            # 取得該目標的邊界框座標，預設為 "-"
            bbox = detection.get(
                "bbox",
                "-",
            )

            # 將名稱、信心分數 (格式化為小數後兩位) 與座標組合成字串，並寫入日誌面板
            self.log_panel.append(
                f"檢出：{name} | "
                f"conf={confidence:.2f} | "
                f"bbox={bbox}"
            )

    # 定義寫入一般訊息至日誌的方法
    def log_message(self, message):
        # 呼叫日誌面板的方法新增該訊息
        self.log_panel.append(
            message
        )