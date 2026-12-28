"""Experiment lifecycle: prepare -> train -> evaluate -> Excel -> complete."""
# 匯入深拷貝函式以避免修改原始設定或資料結構。
from copy import deepcopy
# 匯入讀取與解析 JSON 檔案的模組。
import json
# 匯入處理檔案描述子與同步寫入的作業系統模組。
import os
# 匯入處理檔案系統路徑的類別。
from pathlib import Path
# 匯入序列化串流複製工具。
import shutil
# 匯入建立暫存檔案的模組。
import tempfile
# 匯入執行緒取消事件與互斥鎖。
from threading import Event, Lock
# 匯入產生唯一識別碼的函式。
from uuid import uuid4

# 匯入跨程序檔案鎖以避免重複執行相同專案。
from filelock import FileLock

# 匯入資料集模型、取消例外與檢查、雜湊及儲存工具。
from Model.training_dataset_model import (
    TrainingDatasetModel, ModelCancelled, check_cancel, digest, save_json,
)
# 匯入三階段資料集切分與驗證模組。
from Model import three_stage_dataset as stages
# 匯入訓練指標報表匯出模型。
from Model.training_report_model import TrainingReportModel
# 匯入 Ultralytics YOLO 訓練後端類別。
from Model.yolo_training_backend import UltralyticsTrainingBackend


# 建立程序層級的互斥鎖以防止同一程序同時執行多個訓練任務。
_PROCESS_TRAINING_LOCK = Lock()


# 透過暫存檔複製資料以避免留下不完整的目標檔案。
def atomic_copy(source, target):
    # 將目標路徑轉為路徑物件。
    target = Path(target)
    # 確保目標檔案的父目錄已存在。
    target.parent.mkdir(parents=True, exist_ok=True)
    # 在目標同目錄下建立暫存檔以確保稍後可原子取代。
    fd, temp = tempfile.mkstemp(dir=target.parent, prefix=".checkpoint-")
    # 開啟來源與暫存目標並確保發生例外時清理暫存檔。
    try:
        # 逐區塊複製位元組內容並強制寫入磁碟。
        with Path(source).open("rb") as src, os.fdopen(fd, "wb") as dst:
            # 以每次一 MiB 的緩衝大小複製檔案內容。
            shutil.copyfileobj(src, dst, 1024 * 1024)
            # 清空 Python 寫入緩衝區至作業系統。
            dst.flush()
            # 強制將檔案內容同步寫入儲存裝置。
            os.fsync(dst.fileno())
        # 以原子操作將暫存檔取代為正式目標檔案。
        os.replace(temp, target)
    finally:
        # 若暫存檔仍存在表示取代未完成則將其刪除。
        if os.path.exists(temp):
            os.unlink(temp)


# 協調訓練專案建立、續訓、評估與報表輸出。
class YOLOTrainingModelManager:
    # 設定訓練後端與資料集和報表處理物件。
    def __init__(self, backend=None):
        # 初始化指定的訓練後端或預設使用 Ultralytics 後端。
        self.backend = backend or UltralyticsTrainingBackend()
        # 建立資料集檢查與清單管理模型。
        self.dataset_model = TrainingDatasetModel()
        # 建立訓練評估報表匯出模型。
        self.report_model = TrainingReportModel()

    # 檢查資料集並建立各回合的拆分計畫與專案紀錄。
    def prepare_dataset(self, dataset, stop, publish):
        # 若為原始資料模式則先建立三階段切分資料夾。
        if dataset["mode"] == "raw":
            stages.build(dataset, stop, publish)
        # 載入並驗證切分清單與各回合影像紀錄。
        result = stages.load_split(dataset, stop)
        # 將拆分比例數字串接成冒號分隔字串供介面顯示。
        ratio = ":".join(map(str, dataset["split_ratio"]))
        # 發送資料集已準備完成的事件與各組原圖數量訊息。
        publish({"type": "prepared", "ratio": ratio, "text": f"Train、Valid、Test 原圖數量為 {dataset['split_counts']}"})
        # 回傳影像紀錄與各回合切分計畫。
        return result

    # 建立三階段共用的實驗紀錄。
    def prepare(self, config, stop_event=None, publish=None):
        """Build all splits and manifest, without loading or training a model."""
        # 若未傳入取消事件則建立預設事件物件。
        stop = stop_event or Event()
        # 若未傳入訊息發布函式則使用空函式代替。
        publish = publish or (lambda _: None)
        # 深拷貝設定字典以避免修改呼叫端的原始資料。
        config = deepcopy(config)
        # 若設定要求續訓則拒絕呼叫新實驗準備流程。
        if config["output"].get("resume"):
            raise ValueError("prepare 只接受新訓練設定")
        # 取得資料集設定區塊。
        dataset = config["dataset"]
        # 發布狀態訊息通知使用者即將開始檢查資料集。
        publish({"type": "status", "text": "檢查影像、標記與重複內容"})
        # 執行資料集準備並取得所有影像紀錄與訓練計畫。
        records, plans = self.prepare_dataset(dataset, stop, publish)
        # 檢查每個回合的驗證集與測試集是否缺少任何真值類別。
        for plan in plans:
            for split in ("val", "test"):
                # 找出目前切分中沒有任何真值標註的類別名稱。
                missing = [name for c, name in enumerate(dataset["class_names"])
                           if not any(records[i]["counts"][c] for i in plan["parts"][split])]
                # 若存在缺少的類別則記錄提醒訊息。
                if missing:
                    publish({"type": "log", "text": f"第 {plan['run']} 回合 {split} 無真值類別：{', '.join(missing)}；指標將標示 N/A"})
        # 解析並取得資料集根目錄的絕對路徑。
        root = Path(dataset["dataset_dir"]).resolve()
        # 驗證專案與結果輸出目錄皆為資料集以外的既有資料夾。
        for key in ("project_dir", "results_dir"):
            # 解析輸出目錄的絕對路徑。
            folder = Path(config["output"][key]).resolve()
            # 若路徑不存在或位於資料集目錄內則拋出錯誤。
            if not folder.is_dir() or folder == root or root in folder.parents:
                raise ValueError("輸出位置須為資料集以外的既有資料夾")
        # 產生不重複的十六進位實驗識別碼。
        experiment_id = uuid4().hex
        # 組合本次實驗專案目錄路徑。
        project = Path(config["output"]["project_dir"]).resolve() / ("project_" + experiment_id)
        # 組合本次實驗訓練結果目錄路徑。
        results = Path(config["output"]["results_dir"]).resolve() / ("training_" + experiment_id)
        # 取得目前訓練後端函式庫的版本字串。
        backend_version = self.backend.version
        # 建立實驗專案資料夾。
        project.mkdir()
        # 建立訓練結果資料夾。
        results.mkdir()
        # 輸出各回合訓練與驗證所需的影像清單檔案。
        self.dataset_model.write_lists(project, records, plans, dataset["class_names"])
        # 指定實驗主紀錄檔 experiment.json 的完整路徑。
        manifest_path = project / "experiment.json"
        # 為每個回合設定偵測與分類任務的輸出目錄及專案參照檔。
        for plan in plans:
            # 指定目前回合偵測訓練結果目錄。
            plan["train_dir"] = str(results / f"run_{plan['run']:02d}" / "train")
            # 分類與偵測各自保留續訓檔案。
            cls_dir = Path(plan["train_dir"]).parent / "classify"
            # 在回合計畫中加入分類任務的設定與狀態資訊。
            plan["classification"] = dict(run=plan["run"], seed=plan["seed"], phase="pending",
                                          task="classify", train_dir=str(cls_dir),
                                          data_yaml=str(root / stages.CLS))
            # 在分類權重目錄下儲存指向實驗主紀錄檔的參照資訊。
            save_json(cls_dir / "weights" / "project_reference.json", {"manifest_path": str(manifest_path)})
            # 指定偵測任務權重目錄路徑。
            weights = Path(plan["train_dir"]) / "weights"
            # 建立偵測任務權重目錄。
            weights.mkdir(parents=True)
            # 在偵測權重目錄下儲存指向實驗主紀錄檔的參照資訊。
            save_json(weights / "project_reference.json", {"manifest_path": str(manifest_path)})
        # 組裝完整的實驗主紀錄字典內容。
        manifest = {"schema": 1, "manifest_path": str(manifest_path), "config": config,
                    "class_source": {"path": str(Path(dataset["classes_path"]).resolve()),
                                     "sha256": digest(dataset["classes_path"])},
                    "results_dir": str(results), "backend_version": backend_version,
                    "records": records, "plans": plans, "rows": [], "state": "prepared",
                    "evaluation": {"conf": 0.001, "iou": 0.7, "max_det": 300, "augment": False}}
        # 將實驗主紀錄寫入 JSON 檔案。
        save_json(manifest_path, manifest)
        # 發布日誌通知使用者拆分清單與實驗紀錄已保存。
        publish({"type": "log", "text": f"拆分清單已保存：{manifest_path}"})
        # 回傳實驗主紀錄檔的字串路徑。
        return str(manifest_path)

    # 依設定建立或接續專案並執行訓練。
    def run(self, config, stop_event, publish):
        # 攔截使用者取消例外並轉為標準取消狀態回傳。
        try:
            # 開始前先確認是否已收到取消指令。
            check_cancel(stop_event)
            # 依是否續訓決定讀取既有實驗紀錄或建立新實驗專案。
            if config["output"].get("resume"):
                # 解析使用者選擇的檢查點檔案絕對路徑。
                selected = Path(config["output"]["checkpoint_path"]).resolve()
                # 從同目錄的參照檔讀取對應的實驗主紀錄檔路徑。
                reference = json.loads((selected.parent / "project_reference.json").read_text(encoding="utf-8"))
                # 取得實驗主紀錄檔路徑。
                path = reference["manifest_path"]
            else:
                # 新訓練不指定已存在的檢查點。
                selected = None
                # 準備新實驗專案並取得主紀錄檔路徑。
                path = self.prepare(config, stop_event, publish)
            # 呼叫續訓流程執行所有未完成的訓練階段。
            return self.resume_project(path, stop_event, publish, selected)
        except ModelCancelled:
            # 收到取消例外時回傳已取消狀態字典。
            return {"status": "cancelled"}

    # 讀取專案紀錄並驗證續訓所需的資料。
    def resume_project(self, manifest_path, stop_event=None, publish=None, selected=None):
        """Also recovers prepared projects that have not saved their first epoch."""
        # 若未傳入取消事件則建立預設事件物件。
        stop = stop_event or Event()
        # 若未傳入發布函式則使用空函式代替。
        publish = publish or (lambda _: None)
        # 嘗試以非阻塞方式取得程序級訓練互斥鎖。
        if not _PROCESS_TRAINING_LOCK.acquire(blocking=False):
            raise RuntimeError("同一程序已有訓練工作執行中")
        # 確保離開函式時必定釋放程序級訓練互斥鎖。
        try:
            # 取得實驗紀錄檔專屬的跨程序檔案鎖。
            with FileLock(str(manifest_path) + ".lock", timeout=0):
                # 讀取並解析實驗主紀錄檔內容。
                manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
                # 檢查紀錄格式版本與檔案路徑是否未經搬移。
                if manifest.get("schema") != 1 or Path(manifest["manifest_path"]).resolve() != Path(manifest_path).resolve():
                    raise ValueError("不支援的專案格式或專案已移動")
                # 確認目前環境的後端版本與原專案一致。
                if manifest["backend_version"] != self.backend.version:
                    raise ValueError("續訓須使用與原專案相同的 Ultralytics 版本")
                # 驗證原始影像與標註快照未被更動。
                self.dataset_model.verify_snapshot(manifest, stop)
                # 恢復訓練前核對三階段清單及所有衍生影像。
                dataset = manifest["config"]["dataset"]
                # 若專案記錄了切分清單雜湊值則重新載入並比對。
                if "split_sha256" in dataset:
                    # 保留原專案紀錄的切分清單雜湊值。
                    expected = dataset["split_sha256"]
                    # 重新核對三階段資料夾內容並更新雜湊值。
                    stages.load_split(dataset, stop)
                    # 若雜湊值不符表示分組清單已變更而拒絕續訓。
                    if expected != dataset["split_sha256"]:
                        raise ValueError("分組清單已變更，無法續訓")
                # 若使用者指定檢查點則確認其屬於紀錄中的最新合法快照。
                if selected is not None:
                    # 蒐集主紀錄中所有已提交的分類與偵測續訓快照路徑。
                    committed = [Path(p["recovery"]["checkpoint"]).resolve() for item in manifest["plans"]
                                 for p in (item, item.get("classification", {})) if p.get("recovery")]
                    # 若選定檔案不在合法清單內則拋出錯誤提醒。
                    if selected not in committed:
                        raise ValueError("請選擇 experiment.json 紀錄的最新 resume_0.pt 或 resume_1.pt；不能選 last.pt/best.pt")
                # 執行訓練與評估主流程並妥善更新專案狀態。
                try:
                    return self._execute(manifest, stop, publish)
                except ModelCancelled:
                    # 將專案狀態標記為已停止並寫回紀錄檔。
                    manifest["state"] = "stopped"
                    save_json(manifest_path, manifest)
                    return {"status": "cancelled"}
                except Exception as exc:
                    # 若例外發生時已觸發停止旗標則視為使用者取消。
                    if stop.is_set():
                        manifest["state"] = "stopped"
                        save_json(manifest_path, manifest)
                        return {"status": "cancelled"}
                    # 將專案狀態標記為失敗並記錄例外類型與訊息。
                    manifest["state"] = "failed"
                    manifest["error"] = f"{type(exc).__name__}: {exc}"
                    save_json(manifest_path, manifest)
                    # 重新拋出原始例外供上層處理。
                    raise
        finally:
            # 釋放程序級訓練互斥鎖。
            _PROCESS_TRAINING_LOCK.release()

    # 依回合狀態執行尚未完成的訓練與評估。
    def _train_stage(self, manifest, plan, stop, publish, stage):
        # 取得實驗設定字典。
        config = manifest["config"]
        # 取得實驗主紀錄檔路徑。
        path = manifest["manifest_path"]
        # 讀取目前階段既有的續訓快照資訊。
        recovery = plan.get("recovery")
        # 若存在續訓快照則逐一驗證檢查點與最佳權重檔案完整性。
        if recovery:
            for key in ("checkpoint", "best"):
                if digest(recovery[key]) != recovery[key + "_sha256"]:
                    raise ValueError(f"恢復快照損毀：{recovery[key]}")
        # 若目前階段尚未完成訓練則進行訓練或續訓。
        if plan["phase"] != "trained":
            if recovery:
                # 從快照還原可能因中斷而寫入不完整的最佳權重。
                atomic_copy(recovery["best"], Path(plan["train_dir"]) / "weights" / "best.pt")
            # 更新介面狀態文字顯示目前執行回合與階段名稱。
            publish({"type": "status", "text": f"第 {plan['run']} 回合 {stage}"})
            # 將目前階段標記為訓練中並立即持久化。
            plan["phase"] = "training"
            save_json(path, manifest)
            # 保存可供續訓的權重與提早停止狀態。
            def saved(last, best, epoch, terminal, stopper):
                # 取得權重儲存目錄路徑。
                weights = Path(plan["train_dir"]) / "weights"
                # 在零與一兩個槽位之間交替切換快照編號。
                slot = 1 - plan.get("recovery", {}).get("slot", 1)
                # 指定本輪續訓檢查點快照檔案路徑。
                checkpoint_path = weights / f"resume_{slot}.pt"
                # 指定本輪最佳權重備份快照檔案路徑。
                best_path = weights / f"recovery_best_{slot}.pt"
                # 輪流寫入兩組快照以便寫入失敗時保留上一組權重。
                atomic_copy(last, checkpoint_path)
                atomic_copy(best, best_path)
                # 更新快照路徑、雜湊指紋、已完成週期數與提早停止狀態。
                plan["recovery"] = {
                    "slot": slot, "checkpoint": str(checkpoint_path), "best": str(best_path),
                    "checkpoint_sha256": digest(checkpoint_path), "best_sha256": digest(best_path),
                    "epoch": epoch, "stopper": stopper,
                }
                # 依是否到達終止狀態將階段標記為已完成訓練或訓練中。
                plan["phase"] = "trained" if terminal else "training"
                # 立即將更新後的實驗紀錄寫入磁碟。
                save_json(path, manifest)
                # 若尚未收到停止指令則記錄新快照已保存的日誌。
                if not stop.is_set():
                    publish({"type": "log", "text": f"第 {plan['run']} 回合續訓快照：{checkpoint_path}"})
            # 呼叫訓練後端執行實際訓練並在每個週期保存快照。
            self.backend.train(config, plan, stop, publish, saved)
            # 訓練返回後再次檢查是否收到取消指令。
            check_cancel(stop)
            # 若訓練函式返回卻未標記完成則拒絕宣告成功。
            if plan["phase"] != "trained":
                raise RuntimeError("訓練返回但未保存完成 epoch，拒絕宣告成功")
        # 離開本階段前確認取消狀態。
        check_cancel(stop)

    # 依分類、定位與特徵萃取的順序執行各回合。
    def _execute(self, manifest, stop, publish):
        # 取得實驗設定字典。
        config = manifest["config"]
        # 取得實驗主紀錄檔路徑。
        path = manifest["manifest_path"]
        # 取得資料集類別名稱清單。
        names = config["dataset"]["class_names"]
        # 依序執行每個回合的三階段訓練與評估流程。
        for plan in manifest["plans"]:
            # 每回合開始前檢查是否收到取消指令。
            check_cancel(stop)
            # 若該回合已全部完成則直接跳過。
            if plan["phase"] == "complete":
                continue
            # 舊版專案只恢復原本的偵測工作。
            if "classification" in plan:
                # 取得目前回合的分類子階段計畫。
                cls = plan["classification"]
                # 執行第一階段 YOLO 分類模型訓練。
                self._train_stage(manifest, cls, stop, publish, "1/3 YOLO-cls")
                # 計算並保存分類模型在各資料集上的預測準確率資訊。
                plan["accuracy"] = self.backend.class_probabilities(cls, config, stop, publish)
            # 執行第二階段 YOLO 偵測模型訓練。
            self._train_stage(manifest, plan, stop, publish, "2/3 YOLO-det")
            # 移除本回合的舊結果以避免重新評估時重複匯出。
            new_rows = []
            # 分別對驗證集與測試集評估偵測模型的各項指標。
            for split in ("val", "test"):
                # 更新介面狀態文字通知目前正在評估的組別。
                publish({"type": "status", "text": f"第 {plan['run']} 回合：評估 {split}"})
                # 統計目前組別中每個類別的真值標註樣本數。
                supports = [sum(manifest["records"][i]["counts"][c] for i in plan["parts"][split])
                            for c in range(len(names))]
                # 使用目前回合的最佳權重對指定組別執行評估。
                metrics = self.backend.evaluate(plan["recovery"]["best"], config, plan, split,
                                                manifest["evaluation"], stop)
                # 評估完成後檢查是否收到取消指令。
                check_cancel(stop)
                # 將評估指標轉換為報表列並加入暫存清單。
                new_rows.extend(self.report_model.rows(metrics, names, supports, plan["run"], split))
            # 取代實驗紀錄中本回合既有的舊指標列。
            manifest["rows"] = [r for r in manifest["rows"] if r["run"] != plan["run"]] + new_rows
            # 若專案包含分類設定則執行第三階段局部瑕疵特徵萃取。
            if "classification" in plan:
                # 延遲匯入特徵萃取函式以減少啟動時間與相依性負擔。
                from Model.squeeze_features import extract_features
                # 更新介面狀態文字顯示進入特徵萃取階段。
                publish({"type": "status", "text": "3/3 SqueezeNet萃取瑕疵特徵"})
                # 萃取各組瑕疵區域特徵並將樣本數統計存入計畫。
                plan["features"] = extract_features(config, Path(plan["train_dir"]).parent, stop, publish)
            # 將目前回合標記為全部完成並寫回實驗紀錄。
            plan["phase"] = "complete"
            save_json(path, manifest)
            # 發布目前累積的所有評估指標列供介面更新。
            publish({"type": "metrics", "rows": deepcopy(manifest["rows"])})
            # 每完成一回合評估就匯出目前累積的結果。
            self.report_model.export(Path(manifest["results_dir"]) / "metrics.xlsx", manifest["rows"], manifest)
        # 全部回合結束後再次確認取消狀態。
        check_cancel(stop)
        # 產生並取得最終完整的 Excel 評估報表檔案路徑。
        excel = self.report_model.export(Path(manifest["results_dir"]) / "metrics.xlsx", manifest["rows"], manifest)
        # 更新最終完成狀態前確認未收到取消指令。
        check_cancel(stop)
        # 更新實驗狀態為已完成並記錄報表輸出路徑。
        manifest.update(state="completed", excel_path=excel)
        # 移除先前的錯誤訊息欄位。
        manifest.pop("error", None)
        # 將最終實驗紀錄寫入 JSON 檔案。
        save_json(path, manifest)
        # 發布最終完整的指標列給介面顯示。
        publish({"type": "metrics", "rows": deepcopy(manifest["rows"])})
        # 回傳實驗完成的統計資訊與結果路徑字典。
        return {"status": "completed", "planned_runs": len(manifest["plans"]),
                "completed_runs": sum(p["phase"] == "complete" for p in manifest["plans"]),
                "excel_path": excel, "results_dir": manifest["results_dir"]}