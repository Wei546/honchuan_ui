"""Training orchestration for the first-batch YOLOTrainingView."""

from copy import deepcopy
import math
import os
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot


class TrainingCancelled(Exception):
    """Cooperative cancellation; never terminate a training thread forcibly."""


def _check_cancel(stop_event):
    if stop_event.is_set():
        raise TrainingCancelled()


class _TrainingWorker(QThread):
    event = pyqtSignal(dict)

    def __init__(self, config, manager, devices, parent=None):
        super().__init__(parent)
        self.config = config
        self.manager = manager
        self.devices = devices
        self.stop_event = Event()
        self.outcome = None

    def run(self):
        try:
            config = YOLOTrainingController.validate_config(
                self.config, self.devices, self.stop_event
            )
            _check_cancel(self.stop_event)
            if self.manager is None:
                self.outcome = {"state": "validated", "config": config}
                return
            self.event.emit({"type": "status", "text": "設定驗證通過，交由 Model 準備與執行"})
            result = self.manager.run(
                deepcopy(config), self.stop_event, self.publish
            )
            _check_cancel(self.stop_event)
            result = YOLOTrainingController.validate_result(result)
            if not config["output"]["resume"] and result["planned_runs"] != config["dataset"]["runs"]:
                raise ValueError("Model 完成回合數與使用者要求不一致")
            self.outcome = {
                "state": "completed",
                "result": result,
            }
        except TrainingCancelled:
            self.outcome = {"state": "cancelled"}
        except Exception as exc:
            self.outcome = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def publish(self, event):
        _check_cancel(self.stop_event)
        if not isinstance(event, dict):
            raise ValueError("Model 回報必須是 dictionary")
        # A snapshot prevents later mutation by the worker from changing queued data.
        self.event.emit(deepcopy(event))


class YOLOTrainingController(QObject):
    """Validate inputs, own the worker lifetime, and update the existing View.

    Optional manager contract: run(config, stop_event, publish) -> result.
    No model construction, dataset splitting, training or Excel implementation here.
    """

    idle = pyqtSignal()
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    MODELS = {"yolo11n.pt", "yolo11l.pt", "yolo26n.pt", "yolo26l.pt"}
    OPTIMIZERS = {"auto", "SGD", "Adam", "AdamW"}

    def __init__(self, view, model_manager=None, available_devices=()):
        super().__init__(view)
        self.view = view
        self.model_manager = model_manager
        self.is_running = False
        self._worker = None
        self._closing = False
        self._event_error = None
        self.last_validated_config = None
        self.available_devices = tuple(available_devices)
        self.view.settings_panel.set_available_devices(self.available_devices)
        self.bind_events()
        self.view.set_controller_ready(True)
        if self.model_manager is None:
            self.view.progress_view.start_btn.setText("驗證訓練設定")
            self.view.progress_view.start_btn.setToolTip("本批只驗證設定，尚未接上訓練 Model。")
            self.view.update_status_text("Controller 已連接：目前僅驗證設定")
        else:
            self.view.progress_view.start_btn.setToolTip("驗證設定後交由訓練 Model 執行。")

    def bind_events(self):
        self.view.progress_view.start_btn.clicked.connect(self.handle_start)
        self.view.progress_view.stop_btn.clicked.connect(self.handle_stop)

    @pyqtSlot()
    def handle_start(self):
        if self.is_running or self._closing:
            return
        self.last_validated_config = None
        self._event_error = None
        try:
            config = deepcopy(self.view.get_training_config())
            self.view.reset_training_status()
            self.view.update_status_text("正在驗證訓練設定")
            worker = _TrainingWorker(config, self.model_manager, self.available_devices, self)
            worker.event.connect(self._handle_event, Qt.QueuedConnection)
            worker.finished.connect(self._handle_finished, Qt.QueuedConnection)
            self._worker = worker
            self.is_running = True
            self.view.set_running_state(True)
            worker.start()
        except Exception as exc:
            self.is_running = False
            if self._worker is not None:
                self._worker.deleteLater()
                self._worker = None
            self.view.set_running_state(False)
            self.view.update_status_text(f"無法啟動驗證：{exc}")

    @pyqtSlot()
    def handle_stop(self):
        if not self.is_running or self._worker is None:
            return
        self._worker.stop_event.set()
        self.view.progress_view.stop_btn.setEnabled(False)
        self.view.update_status_text("已要求停止，等待背景工作結束")

    @pyqtSlot(dict)
    def _handle_event(self, event):
        if self._worker is None or self.sender() is not self._worker:
            return
        if self._worker.stop_event.is_set():
            return
        try:
            kind = event.get("type")
            if kind == "status":
                self.view.update_status_text(str(event["text"]))
            elif kind == "log":
                self.view.log_message(str(event["text"]))
            elif kind == "progress":
                values = [event[key] for key in ("run", "runs", "epoch", "epochs")]
                if any(type(value) is not int for value in values):
                    raise ValueError("進度必須為整數")
                run, runs, epoch, epochs = values
                if not (1 <= run <= runs <= 5 and 0 <= epoch <= epochs and epochs > 0):
                    raise ValueError("Model 回報的進度範圍錯誤")
                self.view.update_progress(*values)
            elif kind == "metrics":
                rows = event["rows"]
                if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                    raise ValueError("指標必須是 dictionary 列表")
                self.view.set_metrics(rows)
            else:
                raise ValueError(f"不支援的 Model 事件：{kind}")
        except Exception as exc:
            self._event_error = f"Model 回報格式錯誤：{exc}"
            self.handle_stop()

    @pyqtSlot()
    def _handle_finished(self):
        worker = self._worker
        if worker is None or self.sender() is not worker:
            return
        outcome = worker.outcome or {"state": "failed", "error": "背景工作未回傳結果"}
        cancelled = worker.stop_event.is_set()
        self._worker = None
        self.is_running = False
        worker.deleteLater()
        self.view.set_running_state(False)
        if self._closing:
            self.view.set_controller_ready(False)
        if self._event_error:
            self.view.update_status_text(self._event_error)
        elif outcome["state"] == "failed":
            self.view.update_status_text("執行失敗：" + outcome["error"])
        elif cancelled or outcome["state"] == "cancelled":
            self.view.update_status_text("背景工作已停止；未宣告訓練完成")
        elif outcome["state"] == "validated":
            self.last_validated_config = outcome["config"]
            if outcome["config"]["output"]["resume"]:
                message = "Checkpoint 路徑檢查通過；內容與原專案恢復仍需 Model 驗證"
            else:
                message = "設定與標記檢查通過；尚未拆分資料、訓練或匯出 Excel"
            self.view.update_status_text(message)
        elif outcome["state"] == "completed":
            result = outcome["result"]
            if self._closing:
                self.view.log_message(f"工作完成，Excel：{result['excel_path']}")
            else:
                self.view.show_training_complete(result["excel_path"], result["results_dir"])
        self.idle.emit()

    def shutdown(self):
        """Return False while busy: caller must defer closing the window."""
        self._closing = True
        self.view.set_controller_ready(False)
        if self.is_running:
            self.handle_stop()
            return False
        return True

    @staticmethod
    def _integer(value, name, minimum, maximum):
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{name}須為 {minimum} 至 {maximum} 的整數")
        return value

    @staticmethod
    def _path(value, name, directory=False):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"尚未指定{name}")
        path = Path(value.strip()).expanduser().resolve()
        if not (path.is_dir() if directory else path.is_file()):
            raise ValueError(f"{name}不存在或類型不符：{path}")
        return path

    @classmethod
    def validate_config(cls, raw, available_devices=(), stop_event=None):
        """Read-only preflight. Does not copy, shuffle, create files, or load .pt."""
        stop_event = stop_event or Event()
        _check_cancel(stop_event)
        if not isinstance(raw, dict) or not isinstance(raw.get("output"), dict):
            raise ValueError("缺少 output 設定")
        output = raw["output"]
        if type(output.get("resume")) is not bool:
            raise ValueError("resume 必須為布林值")
        if output["resume"]:
            path = cls._path(output.get("checkpoint_path"), "checkpoint")
            if path.suffix.lower() != ".pt" or path.stat().st_size == 0:
                raise ValueError("Checkpoint 必須是非空的 .pt 檔案")
            # Discard disabled inputs; only the Model can restore original settings.
            return {"output": {"resume": True, "save": True, "checkpoint_path": str(path)}}

        dataset = raw.get("dataset")
        training = raw.get("training")
        if not isinstance(dataset, dict) or not isinstance(training, dict):
            raise ValueError("缺少 dataset 或 training 設定")
        runs = cls._integer(dataset.get("runs"), "獨立訓練次數", 1, 5)
        ratio = dataset.get("split_ratio")
        if not isinstance(ratio, (list, tuple)) or any(type(v) is not int for v in ratio):
            raise ValueError("請選擇 Train:Valid:Test 拆分比例")
        if tuple(ratio) not in ((7, 1, 2), (8, 1, 1)):
            raise ValueError("拆分比例僅支援 7:1:2 或 8:1:1")
        settings = deepcopy(training)
        if settings.get("model") not in cls.MODELS:
            raise ValueError("不支援的 Detection 模型")
        if settings.get("optimizer") not in cls.OPTIMIZERS:
            raise ValueError("不支援的優化器")
        for key, lo, hi in (("epochs", 1, 100000), ("batch", 1, 4096),
                            ("imgsz", 32, 8192), ("patience", 0, 100000)):
            cls._integer(settings.get(key), key, lo, hi)
        if settings["imgsz"] % 32:
            raise ValueError("此介面要求圖片大小為 32 的倍數，請修正輸入值")
        if type(settings.get("augmentation_enabled")) is not bool:
            raise ValueError("資料增強設定必須為布林值")
        device = settings.get("device")
        valid_ids = {identifier for _, identifier in available_devices if type(identifier) is int}
        if device is not None and device != "cpu":
            if type(device) is not int or device not in valid_ids:
                raise ValueError("所選 CUDA 裝置未經偵測確認")
        root = cls._path(dataset.get("dataset_dir"), "資料集資料夾", True)
        if not (root / "images").is_dir() or not (root / "labels").is_dir():
            raise ValueError("資料集必須包含 images 與 labels 子資料夾")
        classes_path = cls._path(dataset.get("classes_path"), "類別名稱檔")
        names = cls._read_names(classes_path)
        count = cls._check_pairs(root, len(names), classes_path, stop_event)
        ntrain = count * ratio[0] // 10
        nvalid = count * ratio[1] // 10
        ntest = count - ntrain - nvalid
        if min(ntrain, nvalid, ntest) == 0:
            raise ValueError(f"圖片數 {count} 不足，按目前比例拆分會有空集合")
        normalized_output = {"resume": False, "save": True, "checkpoint_path": ""}
        if output.get("save") is not True:
            raise ValueError("必須啟用 checkpoint 保存")
        for key in ("project_dir", "results_dir"):
            folder = cls._path(output.get(key), key, True)
            if folder == root or root in folder.parents:
                raise ValueError(f"{key} 請選在資料集外，避免輸出污染資料集")
            if not os.access(folder, os.W_OK | os.X_OK):
                raise ValueError(f"輸出位置無寫入權限：{folder}")
            normalized_output[key] = str(folder)
        _check_cancel(stop_event)
        return {
            "dataset": {"dataset_dir": str(root), "classes_path": str(classes_path),
                        "class_names": names, "runs": runs, "split_ratio": tuple(ratio),
                        "image_count": count, "split_counts": (ntrain, nvalid, ntest)},
            "training": settings, "output": normalized_output,
        }

    @staticmethod
    def _read_names(path):
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".txt":
            names = text.splitlines()
        elif path.suffix.lower() in (".yaml", ".yml"):
            import yaml
            data = yaml.safe_load(text)
            names = data.get("names") if isinstance(data, dict) else None
            if isinstance(names, dict):
                if any(type(key) is not int for key in names) or set(names) != set(range(len(names))):
                    raise ValueError("YAML 類別 ID 須由 0 起連續排列")
                names = [names[key] for key in range(len(names))]
        else:
            raise ValueError("類別檔僅支援 .txt、.yaml 或 .yml")
        if not isinstance(names, list) or not names or any(
            not isinstance(name, str) or not name.strip() for name in names
        ):
            raise ValueError("類別名稱不可為空；classes.txt 不可有空白列")
        names = [name.strip() for name in names]
        if len(names) != len(set(names)):
            raise ValueError("類別名稱不可重複")
        return names

    @classmethod
    def _check_pairs(cls, root, class_count, classes_path, stop_event):
        images = {}
        for path in (root / "images").iterdir():
            _check_cancel(stop_event)
            if path.is_dir():
                raise ValueError("本批採平面 images/labels 結構，請勿放入巢狀資料夾")
            if path.suffix.lower() in cls.IMAGE_EXTENSIONS:
                key = path.stem.casefold()
                if key in images:
                    raise ValueError(f"圖片同名或大小寫衝突：{path.name}")
                images[key] = path
        if not images:
            raise ValueError("images 中沒有支援的圖片")
        labels = {}
        for path in (root / "labels").iterdir():
            _check_cancel(stop_event)
            if path.is_dir():
                raise ValueError("本批採平面 images/labels 結構，請勿放入巢狀資料夾")
            if path.resolve() == classes_path:
                continue
            if path.suffix.lower() == ".txt":
                key = path.stem.casefold()
                if key in labels:
                    raise ValueError(f"標記同名或大小寫衝突：{path.name}")
                labels[key] = path
        if images.keys() - labels.keys():
            raise ValueError("圖片缺少標記；背景圖片請提供空白 .txt：" + str(next(iter(images.keys() - labels.keys()))))
        if labels.keys() - images.keys():
            raise ValueError("標記沒有對應圖片：" + str(next(iter(labels.keys() - images.keys()))))
        for key, image in images.items():
            _check_cancel(stop_event)
            label = labels[key]
            if label.name != image.stem + ".txt":
                raise ValueError(f"標記檔須精確命名為 {image.stem}.txt，避免跨平台配對失敗")
            with label.open(encoding="utf-8-sig") as source:
                for line_number, line in enumerate(source, 1):
                    _check_cancel(stop_event)
                    fields = line.split()
                    if not fields:
                        continue
                    try:
                        if len(fields) != 5:
                            raise ValueError()
                        class_id = int(fields[0])
                        x, y, width, height = map(float, fields[1:])
                        if not (0 <= class_id < class_count and all(math.isfinite(v) for v in (x, y, width, height))
                                and 0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                            raise ValueError()
                    except ValueError:
                        raise ValueError(f"標記格式錯誤：{label.name} 第 {line_number} 行，須為 class_id x y w h") from None
        return len(images)

    @classmethod
    def validate_result(cls, result):
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise ValueError("Model 未確認全部訓練、評估與匯出完成")
        planned = cls._integer(result.get("planned_runs"), "預計回合", 1, 5)
        completed = cls._integer(result.get("completed_runs"), "完成回合", 1, 5)
        if completed != planned:
            raise ValueError("仍有未完成的訓練回合")
        excel = cls._path(result.get("excel_path"), "Excel 結果")
        if excel.suffix.lower() != ".xlsx" or excel.stat().st_size == 0:
            raise ValueError("Model 未產生非空的 .xlsx 結果")
        results = cls._path(result.get("results_dir"), "YOLO 結果資料夾", True)
        return {**result, "excel_path": str(excel), "results_dir": str(results)}
