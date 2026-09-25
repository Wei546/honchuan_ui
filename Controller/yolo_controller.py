class YOLOController:
    def __init__(
        self,
        view,
        model=None,
    ):
        self.view = view
        self.model = model

        self.is_running = False

        self.bind_events()

    def bind_events(self):
        panel = self.view.yolo_panel

        panel.start_btn.clicked.connect(
            self.handle_start
        )

        panel.stop_btn.clicked.connect(
            self.handle_stop
        )

    def handle_start(self):
        if self.is_running:
            return

        weight_path = (
            self.view.yolo_panel
            .get_weight_path()
        )

        confidence = (
            self.view.yolo_panel
            .get_confidence()
        )

        if not weight_path:
            self.view.update_status_text(
                "尚未選擇 YOLO 權重"
            )
            return

        if self.model is None:
            self.view.update_status_text(
                "YOLO Model 尚未注入"
            )
            return

        self.view.update_status_text(
            "YOLO Controller 已接收到啟動命令，"
            f"confidence={confidence:.4f}"
        )

        # 待皇上的 YOLO Model 公開介面確定後，
        # 在此呼叫 Model。
        #
        # 例如：
        # self.model.load_weight(weight_path)
        # self.model.start(confidence)

    def handle_stop(self):
        if not self.is_running:
            return

        # 待 Model 公開介面確定後補上：
        # self.model.stop()

        self.is_running = False

        self.view.yolo_panel.set_running_state(
            False
        )

        self.view.update_status_text(
            "YOLO 推論已停止"
        )

    def shutdown(self):
        if self.is_running:
            self.handle_stop()