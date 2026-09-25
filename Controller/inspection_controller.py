# yolo訓練頁面控制器
from Controller.yolo_training_controller import (
    YOLOTrainingController,
)
#  yolo訓練頁面模組管理
from Model.yolo_training_model_manager import (
    YOLOTrainingModelManager,
)

from Model.multistream_model_manager import (
    MultiStreamModelManager,
)

from Controller.multistream_controller import (
    MultiStreamController,
)

from Controller.yolo_controller import (
    YOLOController,
)


class InspectionController:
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

    def __init__(
        self,
        view,
        yolo_model=None,
    ):
        self.view = view

        # YOLO Model Manager
        self.yolo_model_manager = (
            YOLOTrainingModelManager()
        )
        # Multi-Stream Model Manager
        self.multistream_model_manager = (
            MultiStreamModelManager()
        )

        # Multi-Stream Controller
        self.multistream_controller = (
            MultiStreamController(
                view=(
                    self.view
                    .get_multistream_page()
                ),
                model_manager=(
                    self.multistream_model_manager
                ),
            )
        )

        # YOLO Controller
        self.yolo_controller = (
            YOLOController(
                view=(
                    self.view.get_yolo_page()
                ),
                model=yolo_model,
            )
        )
        # YOLO Training Controller
        self.yolo_training_controller = (
            YOLOTrainingController(
                view=(
                    self.view.get_yolo_training_page()
                ),
                model_manager=(
                    self.yolo_model_manager
                ),
            )
        )

    def shutdown(self):
        self.yolo_controller.shutdown()

        self.multistream_controller.shutdown()

        self.yolo_training_controller.shutdown()