# 從 PyQt5.QtCore 模組匯入物件、執行緒、信號與應用程式核心類別。
from PyQt5.QtCore import QObject, QThread, pyqtSignal, QCoreApplication

# 從 Model.validation_model 模組匯入模型路徑常數、背景標籤、驗證模型與混淆矩陣函式。
from Model.validation_model import MODEL_PATHS, EXTRA, ValidationModel, confusion_matrix


# 定義在背景執行緒中依序載入模型並逐張執行驗證推論的工作執行緒類別。
class ValidationWorker(QThread):
    # 定義發送驗證階段編號、圖片列索引與預測結果字串給介面的信號。
    prediction = pyqtSignal(int, int, str)
    # 定義發送目前驗證階段狀態描述文字給介面的信號。
    stage = pyqtSignal(str)

    # 定義初始化方法並保存待驗證樣本清單與模型建立工廠函式。
    def __init__(self, samples, factory):
        # 呼叫父類別建構子完成 QThread 初始化。
        super().__init__()
        # 儲存包含圖片路徑與真實標註的驗證樣本清單。
        self.samples = samples
        # 儲存根據模型來源名稱建立推論模型實例的工廠函式。
        self.factory = factory
        # 初始化存放完整批次混淆矩陣報告的結果屬性為 None。
        self.result = None
        # 設定驗證提前停止或異常時的預設狀態提示訊息。
        self.message = "驗證已停止，未產生混淆矩陣。"

    # 定義執行緒啟動後執行的三階段模型批次驗證主流程方法。
    def run(self):
        # 初始化目前正在處理的圖片路徑變數以供錯誤發生時記錄檔名。
        path = None
        # 嘗試依序執行所有驗證模型的推論並捕捉執行過程中的任何異常。
        try:
            # 初始化存放各模型驗證混淆矩陣報告的字典。
            reports = {}
            # 依序走訪所有設定的模型來源並從 0 開始計算階段索引。
            for step, source in enumerate(MODEL_PATHS):
                # 檢查執行緒是否已收到外部發出的中斷停止請求。
                if self.isInterruptionRequested():
                    return
                # 在切換至新模型載入階段前將目前圖片路徑重設為空值。
                path = None
                # 發射階段信號通知畫面目前正在進行第幾階段及使用何種模型。
                self.stage.emit(f"第 {step + 1} / 3 階段 {source} 驗證中…")
                # 呼叫模型工廠函式載入並建立目前階段的推論模型物件。
                predict = self.factory(source)
                # 初始化存放本階段所有圖片真實類別與預測類別配對的串列。
                pairs = []
                # 依序走訪每一筆驗證樣本及其列索引位置。
                for row, (path, annotations) in enumerate(self.samples):
                    # 在處理每張圖片前再次檢查是否收到中斷停止請求。
                    if self.isInterruptionRequested():
                        return
                    # 呼叫模型對單張圖片執行推論並取得真實與預測配對結果。
                    results = predict(path, annotations)
                    # 將本張圖片的所有配對結果加入本階段總配對串列中。
                    pairs.extend(results)
                    # 初始化存放本張圖片預測類別顯示文字的串列。
                    names = []
                    # 走訪每筆配對結果並為背景多餘偵測加上誤檢標記。
                    for actual, label in results:
                        # 若真實類別為背景則在預測名稱後方加上誤檢字樣。
                        names.append(f"{label}（誤檢）" if actual == EXTRA else label)
                    # 將本張圖片的預測結果字串以頓號串接並發射信號更新表格。
                    self.prediction.emit(step, row, "、".join(names) or "—")
                # 根據本階段所有樣本的配對結果計算混淆矩陣並存入報告字典。
                reports[source] = confusion_matrix(pairs)
                # 刪除目前階段的模型物件以釋放記憶體與顯示卡資源。
                del predict
            # 若整個三階段流程皆未被中斷則將完整混淆矩陣報告存入結果屬性。
            if not self.isInterruptionRequested():
                self.result = reports
        # 捕捉模型載入或單張圖片推論過程中發生的例外並記錄錯誤訊息。
        except Exception as exc:
            self.message = f"驗證失敗：{path or ''} {exc}"


# 定義協調驗證頁面操作事件與管理背景驗證執行緒生命週期的控制器類別。
class ValidationController(QObject):

    # 定義初始化方法並連接畫面按鈕事件與應用程式結束清理信號。
    def __init__(self, view, factory=ValidationModel):
        # 呼叫父類別建構子並將視圖設為父物件。
        super().__init__(view)
        # 儲存驗證操作頁面視圖實例。
        self.view = view
        # 儲存用於實例化驗證模型的工廠類別或函式。
        self.factory = factory
        # 初始化目前執行中的背景工作執行緒參考為 None。
        self.worker = None
        # 將頁面開始按鈕的點擊信號連接至啟動驗證方法。
        view.start.clicked.connect(self.start)
        # 將頁面停止按鈕的點擊信號連接至中止驗證方法。
        view.stop.clicked.connect(self.stop)
        # 將應用程式即將結束的信號連接至安全關閉執行緒方法。
        QCoreApplication.instance().aboutToQuit.connect(self.shutdown)

    # 定義重新載入驗證樣本並啟動背景驗證執行緒的槽函式。
    def start(self):
        # 若目前已有驗證工作執行緒正在運作則直接返回避免重複啟動。
        if self.worker is not None:
            return
        # 通知視圖中的圖片清單元件重新掃描並載入資料夾樣本。
        self.view.images.reload()
        # 取得重新載入後的驗證樣本清單。
        samples = self.view.images.samples
        # 若樣本清單為空則不啟動驗證直接返回。
        if not samples:
            return
        # 若整批樣本中完全沒有任何瑕疵標註則顯示提示訊息並中止啟動。
        if not any(annotations for _, annotations in samples):
            self.view.status.setText("整批標記都是空白，請至少提供一筆瑕疵標記。")
            return
        # 切換視圖介面為執行中狀態以鎖定操作並啟用停止按鈕。
        self.view.set_running(True)
        # 更新狀態列文字提示即將依序載入模型進行驗證。
        self.view.status.setText("驗證中，將依序載入模型並處理圖片…")
        # 實例化背景驗證工作執行緒並傳入樣本清單與模型工廠。
        self.worker = ValidationWorker(samples, self.factory)
        # 將工作執行緒的階段更新信號連接至狀態列文字設定方法。
        self.worker.stage.connect(self.view.status.setText)
        # 將工作執行緒的逐張預測結果信號連接至視圖表格更新方法。
        self.worker.prediction.connect(self.view.show_prediction)
        # 將工作執行緒的結束信號連接至控制器的收尾處理方法。
        self.worker.finished.connect(self.finish)
        # 啟動背景驗證執行緒開始執行推論任務。
        self.worker.start()

    # 定義在背景驗證執行緒結束後清理資源並顯示結果或狀態的槽函式。
    def finish(self):
        # 取得目前結束的工作執行緒實例參考。
        worker = self.worker
        # 清除控制器的作用中工作執行緒參考。
        self.worker = None
        # 排程安全銷毀已結束的工作執行緒物件以釋放記憶體。
        worker.deleteLater()
        # 將視圖介面恢復為非執行中可操作狀態。
        self.view.set_running(False)
        # 若工作執行緒未產生完整報告則在狀態列顯示停止或失敗訊息。
        if worker.result is None:
            self.view.status.setText(worker.message)
        # 若驗證完整成功則將三階段混淆矩陣報告交由視圖顯示。
        else:
            self.view.show_reports(worker.result)

    # 定義發送中斷請求給背景執行緒並停用停止按鈕的槽函式。
    def stop(self):
        # 若目前存在運作中的背景工作執行緒則執行停止請求流程。
        if self.worker:
            # 設定執行緒中斷請求旗標以通知背景迴圈安全退出。
            self.worker.requestInterruption()
            # 停用停止按鈕防止使用者重複點擊。
            self.view.stop.setEnabled(False)
            # 更新狀態列文字提示正在等待目前單張操作完成後停止。
            self.view.status.setText("正在停止，請等待目前操作完成…")

    # 定義在應用程式關閉前發送停止請求並等待執行緒安全退出的清理方法。
    def shutdown(self):
        # 若目前仍有背景工作執行緒存在則請求停止並阻塞等待其結束。
        if self.worker:
            # 呼叫停止方法通知背景執行緒中斷任務。
            self.stop()
            # 阻塞主執行緒直到背景工作執行緒完全終止退出為止。
            self.worker.wait()