# 模組文件字串說明此程式負責第一批 YOLO 訓練畫面的背景訓練流程編排。
"""Training orchestration for the first-batch YOLOTrainingView."""

# 從 copy 模組匯入 deepcopy 用於深層複製設定與事件資料以避免執行緒間相互修改。
from copy import deepcopy
# 匯入 math 模組用於檢查數值是否為有限浮點數。
import math
# 匯入 os 模組用於檢查目錄的寫入與存取權限。
import os
# 從 pathlib 模組匯入 Path 類別用於處理檔案與目錄路徑。
from pathlib import Path
# 從 threading 模組匯入 Event 類別用於跨執行緒傳遞停止旗標。
from threading import Event
from Model.training_dataset_model import ModelCancelled
# 匯入本機權重清單與檔案檢查函式。
from Model.pretrained_weights import CLS_WEIGHTS, DET_WEIGHTS, pretrained_path

# 從 PyQt5.QtCore 模組匯入執行緒、物件、信號與槽相關元件。
from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot


# 定義代表使用者主動取消訓練的自訂例外類別。
class TrainingCancelled(Exception):
    # 類別文件字串說明應採用協作式取消機制而不強制終止執行緒。
    """Cooperative cancellation; never terminate a training thread forcibly."""


# 定義檢查停止事件是否已觸發並適時拋出取消例外的輔助函式。
def _check_cancel(stop_event):
    # 若停止事件已被設定則拋出 TrainingCancelled 例外以中斷流程。
    if stop_event.is_set():
        raise TrainingCancelled()


# 定義在背景執行緒中執行設定驗證與模型訓練任務的工作執行緒類別。
class _TrainingWorker(QThread):
    # 定義向主執行緒發送字典格式狀態與進度事件的信號。
    event = pyqtSignal(dict)

    # 定義初始化方法並保存訓練設定、模型管理器與可用裝置清單。
    def __init__(self, config, manager, devices, parent=None):
        # 呼叫父類別建構子完成 QThread 初始化。
        super().__init__(parent)
        # 儲存使用者輸入的原始訓練設定字典。
        self.config = config
        # 儲存負責實際訓練流程的模型管理器物件。
        self.manager = manager
        # 儲存系統偵測到的可用運算裝置清單。
        self.devices = devices
        # 建立用於接收外部中止請求的執行緒停止事件物件。
        self.stop_event = Event()
        # 初始化記錄背景工作最終執行結果的屬性為 None。
        self.outcome = None

    # 定義執行緒啟動後執行的主要背景工作流程方法。
    def run(self):
        # 嘗試執行設定驗證與模型訓練並捕捉取消或異常例外。
        try:
            # 呼叫控制器的靜態驗證方法檢查所有設定與資料集配對。
            config = YOLOTrainingController.validate_config(
                # 傳入原始設定字典、可用裝置清單與停止事件。
                self.config, self.devices, self.stop_event
            )
            # 檢查驗證過程中是否收到使用者取消請求。
            _check_cancel(self.stop_event)
            # 若未連接模型管理器則僅完成設定驗證並記錄結果後結束。
            if self.manager is None:
                # 將執行結果設為已驗證狀態並保存正規化後的設定。
                self.outcome = {"state": "validated", "config": config}
                # 提前結束執行緒運作。
                return
            # 發送狀態事件通知畫面設定已通過驗證並即將交由模型執行。
            self.event.emit({"type": "status", "text": "設定驗證通過，交由 Model 準備與執行"})
            # 單獨準備資料時不載入權重也不建立訓練專案。
            if config.get("prepare_only"):
                self.manager.prepare_dataset(config["dataset"], self.stop_event, self.publish)
                self.outcome = {"state": "prepared"}
                return
            result = self.manager.run(
                # 傳入設定副本、停止事件與事件回報回呼函式。
                deepcopy(config), self.stop_event, self.publish
            )
            # 檢查模型執行完畢後是否收到取消請求。
            _check_cancel(self.stop_event)
            # 驗證模型管理器回傳的訓練結果字典格式是否合法。
            result = YOLOTrainingController.validate_result(result)
            # 若為全新訓練則確認實際完成回合數與使用者要求完全相符。
            if not config["output"]["resume"] and result["planned_runs"] != config["dataset"]["runs"]:
                # 若回合數不一致則拋出數值錯誤。
                raise ValueError("Model 完成回合數與使用者要求不一致")
            # 將執行結果記錄為已完成狀態並附上驗證後的結果字典。
            self.outcome = {
                # 設定結果狀態為已完成。
                "state": "completed",
                # 保存模型執行回傳的結果字典。
                "result": result,
            }
        # 若捕捉到使用者主動取消例外則將狀態標記為已取消。
        except (TrainingCancelled, ModelCancelled):
            self.outcome = {"state": "cancelled"}
        # 若捕捉到其他任何執行錯誤則記錄錯誤類型與詳細訊息。
        except Exception as exc:
            self.outcome = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"}

    # 定義供模型管理器在背景安全傳送進度事件至主執行緒的回呼方法。
    def publish(self, event):
        # 發送事件前先檢查是否已收到停止請求。
        _check_cancel(self.stop_event)
        # 確認模型回報的事件資料必須為字典格式。
        if not isinstance(event, dict):
            raise ValueError("Model 回報必須是 dictionary")
        # 發射深層複製的事件字典以避免跨執行緒資料競爭修改。
        self.event.emit(deepcopy(event))


# 定義管理背景訓練執行緒生命週期並同步更新操作介面的控制器類別。
class YOLOTrainingController(QObject):
    # 類別文件字串說明控制器職責為驗證輸入、管理執行緒與更新畫面。
    """Validate inputs, own the worker lifetime, and update the existing View.

    Optional manager contract: run(config, stop_event, publish) -> result.
    No model construction, dataset splitting, training or Excel implementation here.
    """

    # 定義通知外部背景工作已結束並進入閒置狀態的信號。
    idle = pyqtSignal()
    # 定義系統支援讀取的小寫圖片副檔名集合。
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    # 定義介面允許選擇的預訓練 YOLO 模型權重檔名集合。
    MODELS = set(DET_WEIGHTS.values())
    # 僅接受兩款大型分類模型的權重。
    CLS_MODELS = set(CLS_WEIGHTS.values())
    # 定義介面允許選擇的模型訓練優化器名稱集合。
    OPTIMIZERS = {"auto", "SGD", "Adam", "AdamW"}

    # 定義控制器初始化方法並綁定畫面元件與初始狀態。
    def __init__(self, view, model_manager=None, available_devices=()):
        # 呼叫父類別建構子並將視圖設為父物件。
        super().__init__(view)
        # 儲存訓練頁面視圖實例。
        self.view = view
        # 儲存可選的模型管理器實例。
        self.model_manager = model_manager
        # 初始化背景任務執行狀態旗標為 False。
        self.is_running = False
        # 初始化背景工作執行緒參考為 None。
        self._worker = None
        # 初始化視窗正在關閉的狀態旗標為 False。
        self._closing = False
        # 初始化事件格式錯誤訊息暫存屬性為 None。
        self._event_error = None
        # 初始化最近一次驗證通過的設定保存屬性為 None。
        self.last_validated_config = None
        # 將可用的運算裝置清單轉換為不可變元組儲存。
        self.available_devices = tuple(available_devices)
        # 將可用運算裝置清單更新至設定面板下拉選單中。
        self.view.settings_panel.set_available_devices(self.available_devices)
        # 連接畫面按鈕的點擊事件至對應處理槽函式。
        self.bind_events()
        # 通知視圖控制器已完成初始化並準備就緒。
        self.view.set_controller_ready(True)
        # 若尚未接入模型管理器則將按鈕與提示設定為僅驗證設定模式。
        if self.model_manager is None:
            # 修改開始按鈕文字為驗證訓練設定。
            self.view.progress_view.start_btn.setText("驗證訓練設定")
            # 設定開始按鈕的滑鼠懸停提示說明。
            self.view.progress_view.start_btn.setToolTip("本批只驗證設定，尚未接上訓練 Model。")
            # 更新畫面狀態列文字說明目前僅支援驗證設定。
            self.view.update_status_text("Controller 已連接：目前僅驗證設定")
        # 若已接入模型管理器則設定正常執行訓練的按鈕提示。
        else:
            self.view.progress_view.start_btn.setToolTip("驗證設定後交由訓練 Model 執行。")

    # 定義將畫面開始與停止按鈕信號連接至控制器槽函式的方法。
    def bind_events(self):
        # 連接開始按鈕點擊信號至啟動處理槽函式。
        self.view.progress_view.start_btn.clicked.connect(self.handle_start)
        self.view.dataset_panel.prepare_btn.clicked.connect(lambda: self.handle_start(True))
        # 連接停止按鈕點擊信號至中止處理槽函式。
        self.view.progress_view.stop_btn.clicked.connect(self.handle_stop)

    # 定義回應開始按鈕點擊並啟動背景訓練執行緒的槽函式。
    @pyqtSlot()
    def handle_start(self, prepare_only=False):
        # 若目前已有任務在執行或視窗正在關閉則直接忽略操作。
        if self.is_running or self._closing:
            return
        # 清除上一次保存的已驗證設定紀錄。
        self.last_validated_config = None
        # 清除上一次記錄的事件格式錯誤訊息。
        self._event_error = None
        # 嘗試讀取介面設定並建立與啟動背景工作執行緒。
        try:
            # 從視圖取得並深層複製目前使用者設定的訓練參數。
            config = deepcopy(self.view.get_training_config())
            config["prepare_only"] = prepare_only
            # 重設畫面上的進度條、指標表格與訓練日誌狀態。
            self.view.reset_training_status()
            # 更新狀態文字提示正在驗證訓練設定。
            self.view.update_status_text("正在驗證訓練設定")
            # 實例化背景工作執行緒並傳入設定、模型管理器與可用裝置。
            worker = _TrainingWorker(config, self.model_manager, self.available_devices, self)
            # 以佇列連線方式將工作執行緒的事件信號連接至事件處理槽。
            worker.event.connect(self._handle_event, Qt.QueuedConnection)
            # 以佇列連線方式將工作執行緒的結束信號連接至完成處理槽。
            worker.finished.connect(self._handle_finished, Qt.QueuedConnection)
            # 保存目前正在運作的背景工作執行緒參考。
            self._worker = worker
            # 將執行狀態旗標設為 True。
            self.is_running = True
            # 切換視圖介面為執行中狀態以鎖定參數輸入並啟用停止按鈕。
            self.view.set_running_state(True)
            # 啟動背景工作執行緒開始執行任務。
            worker.start()
        # 若在建立或啟動執行緒過程中發生任何錯誤則還原介面狀態。
        except Exception as exc:
            # 將執行狀態旗標重設為 False。
            self.is_running = False
            # 若已建立工作執行緒實例則排程安全銷毀並清除參考。
            if self._worker is not None:
                self._worker.deleteLater()
                self._worker = None
            # 恢復視圖介面為非執行中可編輯狀態。
            self.view.set_running_state(False)
            # 在狀態列顯示無法啟動驗證的具體錯誤原因。
            self.view.update_status_text(f"無法啟動驗證：{exc}")

    # 定義回應停止按鈕點擊並通知背景執行緒中止的槽函式。
    @pyqtSlot()
    def handle_stop(self):
        # 若目前未在執行或沒有有效的工作執行緒則直接返回。
        if not self.is_running or self._worker is None:
            return
        # 設定背景執行緒的停止事件旗標以觸發協作式取消。
        self._worker.stop_event.set()
        # 停用停止按鈕避免使用者重複點擊。
        self.view.progress_view.stop_btn.setEnabled(False)
        # 更新狀態列提示已發出停止請求並正等待背景工作結束。
        self.view.update_status_text("已要求停止，等待背景工作結束")

    # 定義接收背景執行緒回報事件並依類型更新介面的槽函式。
    @pyqtSlot(dict)
    def _handle_event(self, event):
        # 確認發送信號的物件確實為目前作用中的工作執行緒。
        if self._worker is None or self.sender() is not self._worker:
            return
        # 若已發出停止請求則忽略後續傳來的介面更新事件。
        if self._worker.stop_event.is_set():
            return
        # 嘗試解析事件字典內容並更新對應的視圖元件。
        try:
            # 取得事件類型識別字串。
            kind = event.get("type")
            # 若為狀態文字事件則更新狀態列顯示文字。
            if kind == "prepared":
                self.view.dataset_panel.mode.setCurrentIndex(1)
                self.view.dataset_panel.split_combo.setCurrentText(event["ratio"])
                self.view.log_message(event["text"])
            elif kind == "status":
                self.view.update_status_text(str(event["text"]))
            # 若為日誌訊息事件則將文字附加至日誌視窗。
            elif kind == "log":
                self.view.log_message(str(event["text"]))
            # 若為訓練進度事件則驗證數值合法性並更新進度條。
            elif kind == "progress":
                # 依序取出當前回合、總回合數、當前週期與總週期數。
                values = [event[key] for key in ("run", "runs", "epoch", "epochs")]
                # 檢查四項進度數值是否皆為整數型別。
                if any(type(value) is not int for value in values):
                    raise ValueError("進度必須為整數")
                # 解包取得四項進度整數值。
                run, runs, epoch, epochs = values
                # 檢查回合與週期數值是否落在合理的邏輯範圍內。
                if not (1 <= run <= runs <= 5 and 0 <= epoch <= epochs and epochs > 0):
                    raise ValueError("Model 回報的進度範圍錯誤")
                # 將驗證通過的進度數值傳遞給視圖更新顯示。
                self.view.update_progress(*values)
            # 若為評估指標事件則驗證資料結構並更新指標表格。
            elif kind == "metrics":
                # 取得指標資料列清單。
                rows = event["rows"]
                # 檢查資料列是否為由字典組成的串列。
                if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                    raise ValueError("指標必須是 dictionary 列表")
                # 將評估指標資料列設定至視圖表格中顯示。
                self.view.set_metrics(rows)
            # 若收到未定義的事件類型則拋出數值錯誤。
            else:
                raise ValueError(f"不支援的 Model 事件：{kind}")
        # 若事件格式或數值驗證失敗則記錄錯誤並觸發停止流程。
        except Exception as exc:
            self._event_error = f"Model 回報格式錯誤：{exc}"
            self.handle_stop()

    # 定義在背景工作執行緒完全結束後清理資源並呈現最終結果的槽函式。
    @pyqtSlot()
    def _handle_finished(self):
        # 取得目前結束的工作執行緒參考。
        worker = self._worker
        # 確認發送結束信號的物件確實為目前紀錄的工作執行緒。
        if worker is None or self.sender() is not worker:
            return
        # 取得工作執行緒的最終執行結果若無則預設為未回傳結果錯誤。
        outcome = worker.outcome or {"state": "failed", "error": "背景工作未回傳結果"}
        # 記錄工作執行緒是否曾被設定過停止旗標。
        cancelled = worker.stop_event.is_set()
        # 清除控制器的作用中工作執行緒參考。
        self._worker = None
        # 將執行狀態旗標重設為 False。
        self.is_running = False
        # 排程安全釋放已結束的工作執行緒物件記憶體。
        worker.deleteLater()
        # 將視圖介面恢復為非執行中可操作狀態。
        self.view.set_running_state(False)
        # 若目前處於關閉視窗流程則停用控制器的就緒狀態。
        if self._closing:
            self.view.set_controller_ready(False)
        # 若曾發生事件格式解析錯誤則優先顯示該錯誤訊息。
        if self._event_error:
            self.view.update_status_text(self._event_error)
        # 若工作執行失敗則在狀態列顯示具體失敗原因。
        elif outcome["state"] == "prepared":
            self.view.dataset_panel.mode.setCurrentIndex(1)
            self.view.update_status_text("三階段資料已核對完成")
        elif outcome["state"] == "failed":
            self.view.update_status_text("執行失敗：" + outcome["error"])
        # 若工作被使用者取消或中斷則提示未宣告訓練完成。
        elif cancelled or outcome["state"] == "cancelled":
            self.view.update_status_text("背景工作已停止；未宣告訓練完成")
        # 若僅執行設定驗證並通過則保存設定並顯示對應提示訊息。
        elif outcome["state"] == "validated":
            # 保存通過驗證的正規化設定字典。
            self.last_validated_config = outcome["config"]
            # 根據是否為接續訓練模式決定顯示的狀態提示文字。
            if outcome["config"]["output"]["resume"]:
                message = "Checkpoint 路徑檢查通過；內容與原專案恢復仍需 Model 驗證"
            else:
                message = "設定與標記檢查通過；尚未拆分資料、訓練或匯出 Excel"
            # 更新狀態列顯示驗證通過訊息。
            self.view.update_status_text(message)
        # 若完整訓練流程順利完成則依視窗狀態記錄日誌或彈出完成對話框。
        elif outcome["state"] == "completed":
            # 取得模型回傳的最終結果字典。
            result = outcome["result"]
            # 若視窗正在關閉則僅寫入完成日誌而不彈出視窗。
            if self._closing:
                self.view.log_message(f"工作完成，Excel：{result['excel_path']}")
            # 若視窗正常開啟則顯示訓練完成提示並提供結果路徑。
            else:
                self.view.show_training_complete(result["excel_path"], result["results_dir"])
        # 發射閒置信號通知外部控制器已無背景工作在執行。
        self.idle.emit()

    # 定義在視窗嘗試關閉時檢查是否需等待背景任務停止的方法。
    def shutdown(self):
        # 方法文件字串說明忙碌時回傳 False 要求呼叫端延後關閉視窗。
        """Return False while busy: caller must defer closing the window."""
        # 標記控制器已進入關閉視窗流程。
        self._closing = True
        # 鎖定視圖介面防止使用者在關閉過程中觸發新操作。
        self.view.set_controller_ready(False)
        # 若背景仍有訓練任務在執行則發送停止請求並回傳 False 延後關閉。
        if self.is_running:
            self.handle_stop()
            return False
        # 若目前沒有執行中的任務則回傳 True 允許立即關閉視窗。
        return True

    # 定義驗證輸入值是否為指定閉區間內整數的靜態方法。
    @staticmethod
    def _integer(value, name, minimum, maximum):
        # 檢查型別是否嚴格為整數且數值落在上下限範圍內。
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{name}須為 {minimum} 至 {maximum} 的整數")
        # 回傳驗證通過的整數值。
        return value

    # 定義檢查路徑字串非空並驗證其指向的檔案或目錄是否存在的靜態方法。
    @staticmethod
    def _path(value, name, directory=False):
        # 檢查輸入是否為非空白字串。
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"尚未指定{name}")
        # 展開使用者家目錄符號並解析為絕對正規化路徑物件。
        path = Path(value.strip()).expanduser().resolve()
        # 根據期望類型檢查該路徑是否為有效目錄或實體檔案。
        if not (path.is_dir() if directory else path.is_file()):
            raise ValueError(f"{name}不存在或類型不符：{path}")
        # 回傳驗證通過的 Path 物件。
        return path

    # 定義在建立專案與啟動訓練前全面驗證所有設定與資料集的類別方法。
    @classmethod
    def validate_config(cls, raw, available_devices=(), stop_event=None):
        # 方法文件字串說明此方法為唯讀預檢而不修改檔案或載入權重。
        """Read-only preflight. Does not copy, shuffle, create files, or load .pt."""
        # 若未傳入停止事件則建立一個新的預設事件物件。
        stop_event = stop_event or Event()
        # 檢查是否已收到取消請求。
        _check_cancel(stop_event)
        # 確認原始設定與其中的輸出設定皆為字典型別。
        if not isinstance(raw, dict) or not isinstance(raw.get("output"), dict):
            raise ValueError("缺少 output 設定")
        # 取得輸出設定子字典。
        output = raw["output"]
        # 確認是否接續訓練的設定值必須為布林型別。
        if type(output.get("resume")) is not bool:
            raise ValueError("resume 必須為布林值")
        # 若為接續既有專案訓練模式則僅檢查權重檔案路徑並回傳精簡設定。
        if output["resume"]:
            # 驗證檢查點權重檔案路徑是否存在。
            path = cls._path(output.get("checkpoint_path"), "checkpoint")
            # 檢查副檔名是否為 .pt 且檔案大小不為零。
            if path.suffix.lower() != ".pt" or path.stat().st_size == 0:
                raise ValueError("Checkpoint 必須是非空的 .pt 檔案")
            # 回傳接續訓練專用的正規化輸出設定字典。
            return {"output": {"resume": True, "save": True, "checkpoint_path": str(path)}}

        # 取得資料集設定與訓練超參數設定子字典。
        dataset = raw.get("dataset")
        training = raw.get("training")
        # 確認資料集與訓練設定皆為字典型別。
        if not isinstance(dataset, dict) or not isinstance(training, dict):
            raise ValueError("缺少 dataset 或 training 設定")
        # 驗證獨立訓練回合數是否為 1 到 5 之間的整數。
        runs = cls._integer(dataset.get("runs"), "獨立訓練次數", 1, 5)
        # 取得訓練、驗證與測試集的拆分比例設定。
        ratio = dataset.get("split_ratio")
        # 檢查拆分比例是否為由整數組成的串列或元組。
        if not isinstance(ratio, (list, tuple)) or any(type(v) is not int for v in ratio):
            raise ValueError("請選擇 Train:Valid:Test 拆分比例")
        # 檢查拆分比例是否為系統允許的 7:1:2 或 8:1:1 組合。
        if tuple(ratio) not in ((7, 1, 2), (8, 1, 1)):
            raise ValueError("拆分比例僅支援 7:1:2 或 8:1:1")
        # 深層複製訓練參數字典以免修改原始輸入資料。
        settings = deepcopy(training)
        # 未指定分類模型的舊設定沿用 YOLO26L。
        settings.setdefault("cls_model", "yolo26l-cls.pt")
        # 確認分類權重屬於支援的模型。
        if settings["cls_model"] not in cls.CLS_MODELS:
            # 拒絕不支援的分類權重。
            raise ValueError("不支援的 YOLO-cls 模型")
        # 確認偵測權重屬於支援的模型。
        if settings.get("model") not in cls.MODELS:
            raise ValueError("不支援的 Detection 模型")
        # 檢查所選優化器名稱是否在支援的清單中。
        if settings.get("optimizer") not in cls.OPTIMIZERS:
            raise ValueError("不支援的優化器")
        # 逐一檢查訓練週期數、批次大小、圖片尺寸與早停耐心值是否在合法整數範圍內。
        for key, lo, hi in (("epochs", 1, 100000), ("batch", 1, 4096),
                            ("imgsz", 32, 8192), ("patience", 0, 100000)):
            cls._integer(settings.get(key), key, lo, hi)
        # 檢查輸入圖片尺寸是否為 32 的整數倍。
        if settings["imgsz"] % 32:
            raise ValueError("此介面要求圖片大小為 32 的倍數，請修正輸入值")
        # 檢查資料增強開關是否為布林型別。
        if type(settings.get("augmentation_enabled")) is not bool:
            raise ValueError("資料增強設定必須為布林值")
        # 取得使用者指定的運算裝置設定。
        device = settings.get("device")
        # 從可用裝置清單中萃取出所有合法的整數 GPU 編號集合。
        valid_ids = {identifier for _, identifier in available_devices if type(identifier) is int}
        # 若指定非預設且非 CPU 的裝置則驗證其為已偵測到的合法 GPU 編號。
        if device is not None and device != "cpu":
            if type(device) is not int or device not in valid_ids:
                raise ValueError("所選 CUDA 裝置未經偵測確認")
        # 驗證資料集根目錄路徑是否存在。
        root = cls._path(dataset.get("dataset_dir"), "資料集資料夾", True)
        # 已切分的資料只讀取三階段目錄及切分清單。
        from Model.three_stage_dataset import CLASSES
        mode = dataset.get("mode", "raw")
        if mode not in ("raw", "prepared"):
            raise ValueError("不支援的匯入方式")
        source = root / "preform_det" / "data.yaml" if mode == "prepared" else root / "data.yaml"
        classes_path = cls._path(str(dataset.get("classes_path") or source), "類別名稱檔")
        names = cls._read_names(classes_path)
        if names != list(CLASSES):
            raise ValueError("類別順序必須為 bubble、dust、scratch、specks")
        if mode == "raw":
            count = cls._check_pairs(root, len(names), classes_path, stop_event)
            if count < 10:
                raise ValueError("至少需要十張圖片才能切分")
        # 未指定分類尺寸時以 640 像素檢查輸入範圍與步幅。
        if cls._integer(settings.get("cls_size", 640), "分類尺寸", 32, 8192) % 32:
            raise ValueError("分類尺寸須為 32 的倍數")
        inputs = {"dataset_dir": str(root), "classes_path": str(classes_path),
                  "class_names": names, "runs": runs, "split_ratio": tuple(ratio), "mode": mode}
        if raw.get("prepare_only"):
            return {"dataset": inputs, "prepare_only": True}
        # 開始訓練前確認分類模型的本機檔案可用。
        pretrained_path(settings, True)
        # 在建立資料集前一併確認偵測模型的本機檔案可用。
        pretrained_path(settings, False)
        # 初始化正規化後的輸出設定字典。
        normalized_output = {"resume": False, "save": True, "checkpoint_path": ""}
        # 確認必須啟用模型檢查點保存功能。
        if output.get("save") is not True:
            raise ValueError("必須啟用 checkpoint 保存")
        # 逐一檢查專案目錄與結果目錄的位置合法性與寫入權限。
        for key in ("project_dir", "results_dir"):
            # 驗證輸出資料夾路徑是否存在。
            folder = cls._path(output.get(key), key, True)
            # 確保輸出資料夾不可與資料集相同或位於資料集內部。
            if folder == root or root in folder.parents:
                raise ValueError(f"{key} 請選在資料集外，避免輸出污染資料集")
            # 檢查目前程序是否具備該輸出資料夾的寫入與進入權限。
            if not os.access(folder, os.W_OK | os.X_OK):
                raise ValueError(f"輸出位置無寫入權限：{folder}")
            # 將驗證通過的輸出資料夾路徑字串存入正規化輸出設定。
            normalized_output[key] = str(folder)
        # 在回傳前最後一次檢查是否收到取消請求。
        _check_cancel(stop_event)
        # 回傳包含正規化資料集、訓練與輸出設定的完整字典。
        return {
            # 整理並回傳資料集相關路徑、類別名稱、拆分比例與數量統計。
            "dataset": inputs,
            "training": settings, "output": normalized_output,
        }

    # 定義從 .txt 或 .yaml 檔案讀取並驗證類別名稱清單的靜態方法。
    @staticmethod
    def _read_names(path):
        # 以 UTF-8 BOM 編碼讀取類別定義檔的全部文字內容。
        text = path.read_text(encoding="utf-8-sig")
        # 若為純文字檔則按行分割為類別名稱串列。
        if path.suffix.lower() == ".txt":
            names = text.splitlines()
        # 若為 YAML 設定檔則解析並提取其中的 names 欄位。
        elif path.suffix.lower() in (".yaml", ".yml"):
            # 匯入 PyYAML 套件解析 YAML 內容。
            import yaml
            # 安全載入 YAML 文字為 Python 資料結構。
            data = yaml.safe_load(text)
            # 若頂層為字典則取出 names 鍵對應的值。
            names = data.get("names") if isinstance(data, dict) else None
            # 若 names 為編號對應名稱的字典則檢查編號連續性並轉為串列。
            if isinstance(names, dict):
                # 確認字典所有鍵皆為從 0 開始的連續整數。
                if any(type(key) is not int for key in names) or set(names) != set(range(len(names))):
                    raise ValueError("YAML 類別 ID 須由 0 起連續排列")
                # 依類別編號順序提取出類別名稱串列。
                names = [names[key] for key in range(len(names))]
        # 若副檔名非支援的文字或 YAML 格式則拋出數值錯誤。
        else:
            raise ValueError("類別檔僅支援 .txt、.yaml 或 .yml")
        # 檢查類別名稱是否為非空串列且不包含空白字串。
        if not isinstance(names, list) or not names or any(
            not isinstance(name, str) or not name.strip() for name in names
        ):
            raise ValueError("類別名稱不可為空；classes.txt 不可有空白列")
        # 去除每個類別名稱前後多餘的空白字元。
        names = [name.strip() for name in names]
        # 檢查類別名稱串列中是否存在重複的名稱。
        if len(names) != len(set(names)):
            raise ValueError("類別名稱不可重複")
        # 回傳清理並驗證完成的有效類別名稱串列。
        return names

    # 定義核對資料集中所有圖片與標註檔配對關係及標註數值合法性的類別方法。
    @classmethod
    def _check_pairs(cls, root, class_count, classes_path, stop_event):
        # 初始化以不分大小寫主檔名為鍵的圖片路徑字典。
        images = {}
        # 走訪 images 資料夾中的所有項目。
        for path in (root / "images").iterdir():
            # 檢查是否收到停止請求。
            _check_cancel(stop_event)
            # 若發現巢狀子資料夾則拋出僅支援平面結構的錯誤。
            if path.is_dir():
                raise ValueError("本批採平面 images/labels 結構，請勿放入巢狀資料夾")
            # 若檔案副檔名屬於支援的圖片格式則進行名稱衝突檢查與登錄。
            if path.suffix.lower() in cls.IMAGE_EXTENSIONS:
                # 取得不分大小寫的主檔名作為比對鍵值。
                key = path.stem.casefold()
                # 若已存在同名圖片則拋出檔名衝突錯誤。
                if key in images:
                    raise ValueError(f"圖片同名或大小寫衝突：{path.name}")
                # 將圖片路徑存入字典。
                images[key] = path
        # 若 images 資料夾內沒有任何有效圖片則拋出錯誤。
        if not images:
            raise ValueError("images 中沒有支援的圖片")
        # 初始化以不分大小寫主檔名為鍵的標註檔路徑字典。
        labels = {}
        # 走訪 labels 資料夾中的所有項目。
        for path in (root / "labels").iterdir():
            # 檢查是否收到停止請求。
            _check_cancel(stop_event)
            # 若發現巢狀子資料夾則拋出僅支援平面結構的錯誤。
            if path.is_dir():
                raise ValueError("本批採平面 images/labels 結構，請勿放入巢狀資料夾")
            # 若該檔案即為類別定義來源檔則略過不視為標註檔。
            if path.resolve() == classes_path:
                continue
            # 若為文字標註檔則進行名稱衝突檢查與登錄。
            if path.suffix.lower() == ".txt":
                # 取得不分大小寫的主檔名作為比對鍵值。
                key = path.stem.casefold()
                # 若已存在同名標註檔則拋出檔名衝突錯誤。
                if key in labels:
                    raise ValueError(f"標記同名或大小寫衝突：{path.name}")
                # 將標註檔路徑存入字典。
                labels[key] = path
        # 若有圖片缺乏對應的標註檔則拋出缺少標記錯誤。
        if images.keys() - labels.keys():
            raise ValueError("圖片缺少標記；背景圖片請提供空白 .txt：" + str(next(iter(images.keys() - labels.keys()))))
        # 若有多餘的標註檔缺乏對應圖片則拋出孤立標記錯誤。
        if labels.keys() - images.keys():
            raise ValueError("標記沒有對應圖片：" + str(next(iter(labels.keys() - images.keys()))))
        # 逐一檢查每組配對圖片與標註的檔名大小寫一致性與標註內容格式。
        for key, image in images.items():
            # 檢查是否收到停止請求。
            _check_cancel(stop_event)
            # 取得對應的標註檔路徑。
            label = labels[key]
            # 檢查標註檔名稱大小寫是否與圖片主檔名完全一致。
            if label.name != image.stem + ".txt":
                raise ValueError(f"標記檔須精確命名為 {image.stem}.txt，避免跨平台配對失敗")
            # 開啟標註文字檔並逐行驗證每筆標註的欄位數量與數值範圍。
            with label.open(encoding="utf-8-sig") as source:
                # 依序讀取每一行標註內容並從第一行開始編號。
                for line_number, line in enumerate(source, 1):
                    # 檢查是否收到停止請求。
                    _check_cancel(stop_event)
                    # 依空白字元分割該行文字為欄位清單。
                    fields = line.split()
                    # 若為空白行則略過不檢查。
                    if not fields:
                        continue
                    # 嘗試解析類別編號與正規化邊界框座標。
                    try:
                        # 確認每行標註必須包含五個欄位。
                        if len(fields) != 5:
                            raise ValueError()
                        # 將第一個欄位轉換為整數類別編號。
                        class_id = int(fields[0])
                        # 將後方四個欄位轉換為浮點數中心座標與寬高。
                        x, y, width, height = map(float, fields[1:])
                        # 檢查類別編號是否合法且四個正規化座標數值皆在有效範圍內。
                        if not (0 <= class_id < class_count and all(math.isfinite(v) for v in (x, y, width, height))
                                and 0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                            raise ValueError()
                    # 若解析或數值範圍驗證失敗則拋出包含檔名與行號的錯誤訊息。
                    except ValueError:
                        raise ValueError(f"標記格式錯誤：{label.name} 第 {line_number} 行，須為 class_id x y w h") from None
        # 回傳通過驗證的有效圖片與標註配對總組數。
        return len(images)

    # 定義驗證模型管理器回傳的最終訓練結果字典格式與檔案存在性的類別方法。
    @classmethod
    def validate_result(cls, result):
        # 確認回傳結果為字典且狀態為已完成。
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise ValueError("Model 未確認全部訓練、評估與匯出完成")
        # 驗證預計回合數為 1 到 5 之間的整數。
        planned = cls._integer(result.get("planned_runs"), "預計回合", 1, 5)
        # 驗證實際完成回合數為 1 到 5 之間的整數。
        completed = cls._integer(result.get("completed_runs"), "完成回合", 1, 5)
        # 確認實際完成回合數必須等於預計回合數。
        if completed != planned:
            raise ValueError("仍有未完成的訓練回合")
        # 驗證匯出的 Excel 報表檔案路徑是否存在。
        excel = cls._path(result.get("excel_path"), "Excel 結果")
        # 檢查報表副檔名是否為 .xlsx 且檔案大小不為零。
        if excel.suffix.lower() != ".xlsx" or excel.stat().st_size == 0:
            raise ValueError("Model 未產生非空的 .xlsx 結果")
        # 驗證訓練結果輸出資料夾路徑是否存在。
        results = cls._path(result.get("results_dir"), "YOLO 結果資料夾", True)
        # 回傳包含正規化路徑字串的完整結果字典。
        return {**result, "excel_path": str(excel), "results_dir": str(results)}