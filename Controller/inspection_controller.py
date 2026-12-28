# 從 Controller.yolo_training_controller 模組匯入 YOLO 訓練控制器類別。
from Controller.yolo_training_controller import (
    # 匯入負責管理訓練頁面與背景訓練任務的控制器。
    YOLOTrainingController,
)
# 從 Model.yolo_training_model_manager 模組匯入 YOLO 訓練模型管理器類別。
from Model.yolo_training_model_manager import (
    # 匯入負責統籌訓練專案生命週期的模型管理器。
    YOLOTrainingModelManager,
)

# 從 Model.multistream_model_manager 模組匯入三流特徵模型管理器類別。
from Model.multistream_model_manager import (
    # 匯入負責三路特徵擷取與融合的模型管理器。
    MultiStreamModelManager,
)

# 從 Controller.multistream_controller 模組匯入多流研究頁面控制器類別。
from Controller.multistream_controller import (
    # 匯入負責協調多流特徵擷取與顯示的控制器。
    MultiStreamController,
)

# 從 Controller.yolo_controller 模組匯入即時推論頁面控制器類別。
from Controller.yolo_controller import (
    # 匯入負責處理即時推論啟動與停止的控制器。
    YOLOController,
)


# 從 Controller.validation_controller 模組匯入批次驗證控制器類別。
from Controller.validation_controller import ValidationController
# 從 Model.validation_model 模組匯入批次驗證模型類別。
from Model.validation_model import ValidationModel


# 定義統一建立各功能頁面控制器並管理系統關閉資源釋放的主控制器類別。
class InspectionController:
    # 類別文件字串說明系統主控制器的初始化與關閉管理職責。
    """
    系統主控制器。

    職責：
1. 建立 Model Manager。
2. 建立子 Controller。
3. 將各頁面的 View 交給對應 Controller。
4. 程式關閉時統一釋放資源。

    不負責：
1. 三流推論。
2. Feature Fusion。
3. YOLO 推論細節。
4. UI 排版。
    """

    # 定義初始化方法並將主視窗中的各個子頁面連接至對應的模型與控制器。
    def __init__(
        self,
        # 接收包含所有功能分頁的主視窗視圖物件。
        view,
        # 接收可選的即時推論 YOLO 模型實例預設為 None。
        yolo_model=None,
        # 接收建立批次驗證模型的工廠類別或函式預設為 ValidationModel。
        validation_factory=ValidationModel,
    ):
        # 儲存主視窗視圖實例參考。
        self.view = view
        # 實例化驗證頁面控制器並綁定驗證分頁視圖與模型工廠。
        self.validation_controller = ValidationController(
            # 取得驗證分頁視圖並傳入模型工廠。
            view.get_validate_page(), validation_factory
        )

        # 實例化負責管理 YOLO 訓練專案的模型管理器。
        self.yolo_model_manager = (
            YOLOTrainingModelManager()
        )
        # 實例化負責管理三流特徵擷取與融合的模型管理器。
        self.multistream_model_manager = (
            MultiStreamModelManager()
        )

        # 實例化多流研究控制器並連接研究分頁視圖與三流特徵管理器。
        self.multistream_controller = (
            MultiStreamController(
                # 取得並傳入多流研究分頁視圖。
                view=(
                    self.view
                    .get_multistream_page()
                ),
                # 傳入已建立的三流特徵模型管理器。
                model_manager=(
                    self.multistream_model_manager
                ),
            )
        )

        # 實例化即時推論控制器並連接推論分頁視圖與指定的 YOLO 模型。
        self.yolo_controller = (
            YOLOController(
                # 取得並傳入即時推論分頁視圖。
                view=(
                    self.view.get_yolo_page()
                ),
                # 傳入外部注入的 YOLO 推論模型實例。
                model=yolo_model,
            )
        )
        # 實例化訓練控制器並連接訓練分頁視圖與 YOLO 訓練模型管理器。
        self.yolo_training_controller = (
            YOLOTrainingController(
                # 取得並傳入模型訓練分頁視圖。
                view=(
                    self.view.get_yolo_training_page()
                ),
                # 傳入已建立的 YOLO 訓練模型管理器。
                model_manager=(
                    self.yolo_model_manager
                ),
            )
        )

    # 定義在應用程式關閉時依序通知所有子頁面控制器安全結束與釋放資源的方法。
    def shutdown(self):
        # 通知批次驗證控制器停止背景工作並釋放資源。
        self.validation_controller.shutdown()
        # 通知即時推論控制器停止推論並切回待機狀態。
        self.yolo_controller.shutdown()

        # 通知多流研究控制器清空特徵張量並釋放顯示卡快取。
        self.multistream_controller.shutdown()

        # 通知 YOLO 訓練控制器中止背景訓練任務並清理執行緒。
        self.yolo_training_controller.shutdown()