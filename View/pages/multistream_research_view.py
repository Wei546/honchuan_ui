# 從 PyQt5.QtWidgets 模組匯入基礎視窗元件、水平與垂直版面配置器及文字標籤元件。
from PyQt5.QtWidgets import (
    # 匯入所有介面的基礎視窗元件類別。
    QWidget,
    # 匯入水平排列子元件的版面配置器。
    QHBoxLayout,
    # 匯入垂直排列子元件的版面配置器。
    QVBoxLayout,
    # 匯入用於顯示靜態文字的標籤元件。
    QLabel,
)

# 從 View.components.multistream_panel 模組匯入多流研究控制面板元件。
from View.components.multistream_panel import (
    # 匯入提供特徵流勾選與融合選項的控制面板類別。
    MultiStreamPanel,
)

# 從 View.components.offline_analysis_panel 模組匯入離線分析影像選擇面板元件。
from View.components.offline_analysis_panel import (
    # 匯入負責單張影像檔案選取與路徑管理的面板類別。
    OfflineAnalysisPanel,
)

# 從 View.components.feature_map_view 模組匯入特徵圖視覺化顯示元件。
from View.components.feature_map_view import (
    # 匯入負責切換並繪製各層特徵圖的顯示元件類別。
    FeatureMapView,
)

# 從 View.components.log_panel 模組匯入執行日誌記錄面板元件。
from View.components.log_panel import (
    # 匯入用於捲動顯示研究流程文字紀錄的面板類別。
    LogPanel,
)


# 定義整合特徵圖顯示、影像選擇、多流控制與日誌紀錄的研究主頁面元件類別。
class MultiStreamResearchView(QWidget):

    # 定義初始化方法並建立所有子介面元件與組裝頁面版面配置。
    def __init__(self):
        # 呼叫父類別建構子完成 QWidget 初始化。
        super().__init__()

        # 實例化頁面所需的各項功能子元件。
        self.create_components()
        # 建構並套用頁面的左右分欄版面配置。
        self.build_layout()

    # 定義建立並實例化特徵圖視圖、輸入面板、控制面板與日誌面板的方法。
    def create_components(self):
        # 實例化左側顯示各流與融合特徵圖的視覺化元件。
        self.feature_map_view = (
            FeatureMapView()
        )

        # 實例化右側上方的離線影像選擇與分析面板元件。
        self.offline_panel = (
            OfflineAnalysisPanel()
        )

        # 建立輸入面板別名參考以便控制器統一存取影像路徑介面。
        self.input_panel = (
            self.offline_panel
        )

        # 實例化右側中段的多流特徵擷取與融合控制面板元件。
        self.multistream_panel = (
            MultiStreamPanel()
        )

        # 實例化右側下方的研究流程日誌顯示面板元件。
        self.log_panel = LogPanel()

    # 定義組裝左側特徵圖顯示區與右側操作控制區的水平版面配置方法。
    def build_layout(self):
        # 建立最外層水平排列的主版面配置器。
        main_layout = QHBoxLayout()

        # 建立容納左側特徵圖視圖的垂直版面配置器。
        left_layout = QVBoxLayout()
        # 建立容納右側控制面板與日誌區的垂直版面配置器。
        right_layout = QVBoxLayout()

        # 將特徵圖顯示元件加入左側版面並設定延展係數為 1 以填滿左側空間。
        left_layout.addWidget(
            # 傳入特徵圖視覺化顯示元件。
            self.feature_map_view,
            # 設定垂直延展權重為 1。
            stretch=1,
        )

        # 將離線影像選擇面板加入右側垂直版面最上方。
        right_layout.addWidget(
            self.offline_panel
        )

        # 將多流特徵控制面板加入右側垂直版面中段。
        right_layout.addWidget(
            self.multistream_panel
        )

        # 在日誌面板上方加入研究流程紀錄標題文字標籤。
        right_layout.addWidget(
            QLabel("研究流程紀錄")
        )

        # 將日誌面板加入右側垂直版面底部並設定延展係數為 1 以填滿剩餘高度。
        right_layout.addWidget(
            # 傳入研究流程日誌面板元件。
            self.log_panel,
            # 設定垂直延展權重為 1。
            stretch=1,
        )

        # 將左側版面配置加入主水平配置並設定寬度延展比例為 4。
        main_layout.addLayout(
            # 傳入左側垂直版面配置器。
            left_layout,
            # 設定左側區域的水平寬度比例權重為 4。
            stretch=4,
        )

        # 將右側版面配置加入主水平配置並設定寬度延展比例為 1。
        main_layout.addLayout(
            # 傳入右側垂直版面配置器。
            right_layout,
            # 設定右側控制區的水平寬度比例權重為 1。
            stretch=1,
        )

        # 將組裝完成的主版面配置套用至當前研究頁面視圖。
        self.setLayout(
            main_layout
        )
    # 定義從輸入面板取得使用者選擇的原始彩色影像檔案路徑的方法。
    def get_rgb_image_path(self):
        # 檢查輸入面板物件是否具備取得影像路徑的方法屬性。
        if hasattr(
            # 傳入輸入面板實例。
            self.input_panel,
            # 指定檢查的方法名稱字串。
            "get_image_path",
        ):
            # 呼叫輸入面板的方法並回傳選定的彩色影像路徑。
            return (
                # 存取輸入面板並呼叫取得路徑方法。
                self.input_panel
                .get_image_path()
            )

        # 若輸入面板不支援該方法則回傳空字串。
        return ""

    # 定義從輸入面板取得使用者選擇的梯度影像檔案路徑的方法。
    def get_gradient_image_path(self):
        # 檢查輸入面板物件是否具備取得影像路徑的方法屬性。
        if hasattr(
            # 傳入輸入面板實例。
            self.input_panel,
            # 指定檢查的方法名稱字串。
            "get_image_path",
        ):
            # 呼叫輸入面板的方法並回傳選定的梯度影像路徑。
            return (
                # 存取輸入面板並呼叫取得路徑方法。
                self.input_panel
                .get_image_path()
            )

        # 若輸入面板不支援該方法則回傳空字串。
        return ""
    # 定義更新多流控制面板狀態文字並同步記錄至研究日誌的方法。
    def update_stream_status(self, text):
        # 呼叫多流控制面板的狀態更新方法刷新面板狀態顯示。
        self.multistream_panel.update_stream_status(
            text
        )

        # 同時將該狀態訊息附加至下方研究流程日誌面板中保存。
        self.log_panel.append(
            text
        )

    # 定義通知多流控制面板特徵是否已準備就緒以切換按鈕可用狀態的方法。
    def set_feature_ready(self, ready):
        # 將就緒狀態布林值傳遞給多流控制面板以啟用或停用相關操作按鈕。
        self.multistream_panel.set_feature_ready(
            ready
        )

    # 定義將一般流程訊息附加顯示至下方研究日誌面板的方法。
    def log_message(self, message):
        # 呼叫日誌面板的附加方法將訊息寫入紀錄視窗。
        self.log_panel.append(
            message
        )