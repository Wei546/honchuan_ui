# 引入 PyQt5 核心視窗與佈局元件模組
from PyQt5.QtWidgets import (
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
)

# 引入自定義的多流控制面板元件
from View.components.multistream_panel import (
    MultiStreamPanel,
)

# 引入自定義的離線分析面板元件
from View.components.offline_analysis_panel import (
    OfflineAnalysisPanel,
)

# 引入自定義的特徵圖顯示元件
from View.components.feature_map_view import (
    FeatureMapView,
)

# 引入自定義的日誌面板元件
from View.components.log_panel import (
    LogPanel,
)


# 定義多流研究頁面類別，繼承自 QWidget
class MultiStreamResearchView(QWidget):
    # 多流研究頁面。
    # 用途：
    #     1. 載入研究影像。
    #     2. 執行第一、第二、第三流特徵擷取。
    #     3. 顯示各流 Feature Maps。
    #     4. 執行 Feature Fusion。
    #     5. 顯示融合特徵。
    #     6. 後續加入 PCA 分析。
    # 此頁不顯示即時相機串流。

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
        # 實例化特徵圖顯示元件
        self.feature_map_view = (
            FeatureMapView()
        )

        # 實例化離線分析面板元件
        self.offline_panel = (
            OfflineAnalysisPanel()
        )

        # 建立輸入面板別名，供控制器存取
        self.input_panel = (
            self.offline_panel
        )

        # 實例化多流控制面板元件
        self.multistream_panel = (
            MultiStreamPanel()
        )

        # 實例化日誌與紀錄面板元件
        self.log_panel = LogPanel()

    # 定義建構畫面排版佈局的方法
    def build_layout(self):
        # 建立主排版為水平佈局 (將畫面分為左右兩大塊)
        main_layout = QHBoxLayout()

        # 建立左側排版為垂直佈局
        left_layout = QVBoxLayout()
        # 建立右側排版為垂直佈局
        right_layout = QVBoxLayout()

        # 將特徵圖顯示元件加入左側佈局，並設定 stretch=1 讓其佔滿剩餘空間
        left_layout.addWidget(
            self.feature_map_view,
            stretch=1,
        )

        # 將離線分析面板加入右側佈局
        right_layout.addWidget(
            self.offline_panel
        )

        # 將多流控制面板加入右側佈局
        right_layout.addWidget(
            self.multistream_panel
        )

        # 建立並加入「研究流程紀錄」文字標籤至右側佈局
        right_layout.addWidget(
            QLabel("研究流程紀錄")
        )

        # 將日誌紀錄面板加入右側佈局，並設定 stretch=1 讓其填滿下方剩餘空間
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
    # 定義取得 RGB 影像路徑的方法
    def get_rgb_image_path(self):
        if hasattr(
            self.input_panel,
            "get_image_path",
        ):
            return (
                self.input_panel
                .get_image_path()
            )

        return ""

    # 定義取得 Gradient 影像路徑的方法
    def get_gradient_image_path(self):
        if hasattr(
            self.input_panel,
            "get_image_path",
        ):
            return (
                self.input_panel
                .get_image_path()
            )

        return ""
    # 定義更新多流處理狀態文字的方法
    def update_stream_status(self, text):
        # 呼叫多流面板的方法來更新其介面上的狀態顯示
        self.multistream_panel.update_stream_status(
            text
        )

        # 同時將該狀態文字附加到日誌面板中保存
        self.log_panel.append(
            text
        )

    # 定義設定特徵是否準備就緒的方法
    def set_feature_ready(self, ready):
        # 呼叫多流面板的方法，用以啟用或禁用特定的後續按鈕（如融合按鈕）
        self.multistream_panel.set_feature_ready(
            ready
        )

    # 定義寫入一般訊息至日誌的方法
    def log_message(self, message):
        # 呼叫日誌面板的方法新增該訊息
        self.log_panel.append(
            message
        )