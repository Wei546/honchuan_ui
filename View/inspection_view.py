
# 引入 PyQt5 核心視窗、垂直與水平排版、按鈕以及堆疊視窗元件。
from PyQt5.QtWidgets import (
    QButtonGroup,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QStackedWidget,
)
from View.pages.validate_view import ValidateView
# 引入自定義的yolo training頁面元件。
from View.pages.yolo_training_view import (
    YOLOTrainingView,
)
# 引入自定義的 YOLO 即時推論頁面元件。
from View.pages.yolo_inference_view import (
    YOLOInferenceView,
)

# 引入自定義的多流研究頁面元件。
from View.pages.multistream_research_view import (
    MultiStreamResearchView,
)


# 定義系統主視窗類別，繼承自 QWidget。
class InspectionView(QWidget):


    # 定義 三階段訓練頁面在堆疊容器中的索引值為 0。
    YOLO_TRAINING_PAGE_INDEX = 0
    # 定義 YOLO 頁面在堆疊容器中的索引值為 1。
    YOLO_PAGE_INDEX = 1
    # 定義多流研究頁面在堆疊容器中的索引值為 2。
    MULTISTREAM_PAGE_INDEX = 2

    # 類別初始化方法。
    def __init__(self):
        # 呼叫父類別 QWidget 的初始化方法。
        super().__init__()

        # 設定視窗基本屬性。
        self.setup_window()
        # 建立畫面所需的各項元件。
        self.create_components()
        # 組裝並設定畫面的排版佈局。
        self.build_layout()
        # 綁定視窗內部的按鈕切換事件。
        self.bind_internal_events()

        # 預設顯示 YOLO 即時推論頁面。
        self.show_yolo_page()

    # 定義設定視窗屬性的方法。
    def setup_window(self):
        # 設定主視窗的標題。
        self.setWindowTitle(
            "瓶胚視覺檢測與多流研究平台"
        )

        # 設定主視窗的初始寬度與高度。
        self.resize(
            1440,
            900,
        )

    # 定義建立與實例化子元件的方法。
    def create_components(self):
        # 實例化上方導覽列的 三階段訓練切換按鈕。
        self.yolo_training_nav_btn = QPushButton(
            "三階段訓練"
        )

        # 實例化上方導覽列的 YOLO 切換按鈕。
        self.yolo_nav_btn = QPushButton(
            "YOLO 即時推論"
        )

        # 實例化上方導覽列的多流研究切換按鈕。
        self.multistream_nav_btn = QPushButton(
            "多流研究流程"
        )


        # 設定 三階段訓練按鈕為可核取狀態。
        self.yolo_training_nav_btn.setCheckable(True)
        # 設定 YOLO 按鈕為可核取狀態。
        self.yolo_nav_btn.setCheckable(True)
        # 設定多流研究按鈕為可核取狀態。
        self.multistream_nav_btn.setCheckable(True)
        self.validate_nav_btn = QPushButton("批次驗證")
        self.validate_nav_btn.setCheckable(True)
        self.navigation = QButtonGroup(self)
        for button in (self.yolo_nav_btn, self.yolo_training_nav_btn,
                       self.multistream_nav_btn, self.validate_nav_btn):
            self.navigation.addButton(button)

        # 實例化 三階段訓練頁面物件。
        self.yolo_training_page = (
            YOLOTrainingView()
        )

        # 實例化 YOLO 即時推論頁面物件。
        self.yolo_page = (
            YOLOInferenceView()
        )
        
        # 實例化多流研究頁面物件。
        self.multistream_page = (
            MultiStreamResearchView()
        )


        # 實例化堆疊視窗元件，作為頁面的容器。
        self.page_stack = QStackedWidget()

        # 將 三階段訓練頁面加入堆疊容器。
        self.page_stack.addWidget(
            self.yolo_training_page
        )

        # 將 YOLO 即時推論頁面加入堆疊容器。
        self.page_stack.addWidget(
            self.yolo_page
        )

        # 將多流研究頁面加入堆疊容器。
        self.page_stack.addWidget(
            self.multistream_page
        )
        self.validate_page = ValidateView()
        self.page_stack.addWidget(self.validate_page)


    # 定義建構畫面排版佈局的方法。
    def build_layout(self):
        # 建立根排版為垂直佈局。
        root_layout = QVBoxLayout()

        # 建立導覽列排版為水平佈局。
        navigation_layout = QHBoxLayout()

        # 將 YOLO 切換按鈕加入導覽列。
        navigation_layout.addWidget(
            self.yolo_nav_btn
        )

        # 將 三階段訓練切換按鈕加入導覽列。
        navigation_layout.addWidget(
            self.yolo_training_nav_btn
        )

        # 將多流研究切換按鈕加入導覽列。
        navigation_layout.addWidget(
            self.multistream_nav_btn
        )

        # 在導覽列右側加入彈性空間，讓按鈕靠左對齊。
        navigation_layout.addWidget(self.validate_nav_btn)
        navigation_layout.addStretch()

        # 將水平導覽列加入根排版。
        root_layout.addLayout(
            navigation_layout
        )

        # 將頁面堆疊容器加入根排版，並設定 stretch=1 讓其填滿下方空間。
        root_layout.addWidget(
            self.page_stack,
            stretch=1,
        )

        # 將組裝好的根排版套用到主視窗。
        self.setLayout(
            root_layout
        )

    # 定義綁定內部按鈕事件的方法。
    def bind_internal_events(self):

        # 將 三階段訓練按鈕的點擊事件連接到顯示 三階段訓練頁面的方法。
        self.yolo_training_nav_btn.clicked.connect(
            self.show_yolo_training_page
        )
        # 將 YOLO 按鈕的點擊事件連接到顯示 YOLO 頁面的方法。
        self.yolo_nav_btn.clicked.connect(
            self.show_yolo_page
        )

        # 將多流研究按鈕的點擊事件連接到顯示多流研究頁面的方法。
        self.multistream_nav_btn.clicked.connect(
            self.show_multistream_page
        )
        self.validate_nav_btn.clicked.connect(self.show_validate_page)

    # 切換到模型驗證頁面。
    def show_validate_page(self):
        self.page_stack.setCurrentWidget(self.validate_page)
        self.validate_nav_btn.setChecked(True)

    # 回傳驗證頁面供控制器綁定事件。
    def get_validate_page(self):
        return self.validate_page

    # 切換到 三階段訓練頁面並同步導覽按鈕狀態。
    def show_yolo_training_page(self):
        # 將堆疊容器的當前索引切換至 三階段訓練頁面。
        self.page_stack.setCurrentIndex(
            self.YOLO_TRAINING_PAGE_INDEX
        )

        # 將 三階段訓練按鈕設為選中狀態。
        self.yolo_training_nav_btn.setChecked(True)
        # 將 YOLO 按鈕設為未選中狀態。
        self.yolo_nav_btn.setChecked(False)
        # 將多流研究按鈕設為未選中狀態。
        self.multistream_nav_btn.setChecked(False)

    # 定義切換顯示 YOLO 頁面的方法。
    def show_yolo_page(self):
        # 將堆疊容器的當前索引切換至 YOLO 頁面。
        self.page_stack.setCurrentIndex(
            self.YOLO_PAGE_INDEX
        )

        # 將 YOLO 按鈕設為選中狀態。
        self.yolo_nav_btn.setChecked(True)
        # 將多流研究按鈕設為未選中狀態。
        self.multistream_nav_btn.setChecked(False)

    # 定義切換顯示多流研究頁面的方法。
    def show_multistream_page(self):
        # 將堆疊容器的當前索引切換至多流研究頁面。
        self.page_stack.setCurrentIndex(
            self.MULTISTREAM_PAGE_INDEX
        )

        # 將 YOLO 按鈕設為未選中狀態。
        self.yolo_nav_btn.setChecked(False)
        # 將多流研究按鈕設為選中狀態。
        self.multistream_nav_btn.setChecked(True)
    # 回傳 三階段訓練頁面供控制器使用。
    def get_yolo_training_page(self):
        # 回傳 三階段訓練頁面實例，供 Controller 操作。
        return self.yolo_training_page

    # 定義對外提供 YOLO 頁面物件的 Getter 方法。
    def get_yolo_page(self):
        # 回傳 YOLO 頁面實例，供 Controller 操作。
        return self.yolo_page

    # 定義對外提供多流研究頁面物件的 Getter 方法。
    def get_multistream_page(self):
        # 回傳多流研究頁面實例，供 Controller 操作。
        return self.multistream_page
