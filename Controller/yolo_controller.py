# 定義管理即時推論頁面啟動與停止流程的控制器類別。
class YOLOController:
    # 定義初始化方法並保存畫面視圖、模型實例與執行狀態。
    def __init__(
        self,
        # 接收即時推論操作介面視圖物件。
        view,
        # 接收可選的即時推論模型實例預設為 None。
        model=None,
    ):
        # 儲存即時推論頁面視圖實例。
        self.view = view
        # 儲存用於執行影像推論的模型實例。
        self.model = model

        # 初始化推論任務的執行狀態旗標為 False。
        self.is_running = False

        # 呼叫方法綁定介面按鈕的操作事件。
        self.bind_events()

    # 定義將推論面板的啟動與停止按鈕連接至對應處理函式的方法。
    def bind_events(self):
        # 取得視圖中的 YOLO 操作面板元件。
        panel = self.view.yolo_panel

        # 將啟動按鈕的點擊信號連接至開始處理方法。
        panel.start_btn.clicked.connect(
            # 指定啟動按鈕點擊時執行的處理函式。
            self.handle_start
        )

        # 將停止按鈕的點擊信號連接至停止處理方法。
        panel.stop_btn.clicked.connect(
            # 指定停止按鈕點擊時執行的處理函式。
            self.handle_stop
        )

    # 定義檢查權重路徑與模型可用性並處理啟動推論要求的方法。
    def handle_start(self):
        # 若目前已經處於推論執行狀態則直接返回避免重複啟動。
        if self.is_running:
            return

        # 從推論面板取得使用者選定的模型權重檔案路徑。
        weight_path = (
            # 存取操作面板並呼叫取得權重路徑的方法。
            self.view.yolo_panel
            .get_weight_path()
        )

        # 從推論面板取得使用者設定的偵測信心度門檻值。
        confidence = (
            # 存取操作面板並呼叫取得信心度數值的方法。
            self.view.yolo_panel
            .get_confidence()
        )

        # 若尚未選擇有效的模型權重路徑則更新狀態提示並中止啟動。
        if not weight_path:
            # 在畫面狀態列顯示尚未選擇 YOLO 權重的提示訊息。
            self.view.update_status_text(
                "尚未選擇 YOLO 權重"
            )
            return

        # 若控制器尚未注入推論模型實例則更新狀態提示並中止啟動。
        if self.model is None:
            # 在畫面狀態列顯示模型尚未注入的提示訊息。
            self.view.update_status_text(
                "YOLO Model 尚未注入"
            )
            return

        # 在畫面狀態列顯示已接收到啟動命令與設定的信心度門檻數值。
        self.view.update_status_text(
            # 顯示啟動命令接收成功的提示前綴。
            "YOLO Controller 已接收到啟動命令，"
            # 附上格式化至小數點後四位的信心度數值。
            f"confidence={confidence:.4f}"
        )


    # 定義處理停止推論要求並還原介面與控制器狀態的方法。
    def handle_stop(self):
        # 若目前未在執行推論任務則直接返回不進行任何操作。
        if not self.is_running:
            return


        # 將控制器的執行狀態旗標重設為 False 以切回待機狀態。
        self.is_running = False

        # 通知操作面板將介面按鈕恢復為非執行中狀態。
        self.view.yolo_panel.set_running_state(
            # 傳入布林值 False 表示停止執行。
            False
        )

        # 在畫面狀態列顯示推論已經停止的提示訊息。
        self.view.update_status_text(
            "YOLO 推論已停止"
        )

    # 定義在關閉推論頁面時安全中止尚在執行推論任務的方法。
    def shutdown(self):
        # 若目前仍有推論任務正在執行則呼叫停止處理方法進行清理。
        if self.is_running:
            self.handle_stop()