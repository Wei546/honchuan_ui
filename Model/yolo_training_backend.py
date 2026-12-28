"""Version-bounded Ultralytics adapter; no Qt or Controller imports."""
import gc
from importlib.metadata import version
from pathlib import Path

from Model.training_dataset_model import check_cancel
# 匯入本機預訓練權重的路徑查詢函式。
from Model.pretrained_weights import pretrained_path


# 封裝 Ultralytics 的訓練與評估流程。
class UltralyticsTrainingBackend:
    SUPPORTED_VERSION = "8.4.0"

    # 確認安裝版本符合訓練介面支援的版本。
    @property
    def version(self):
        installed = version("ultralytics")
        if installed != self.SUPPORTED_VERSION:
            raise RuntimeError(f"本批適配 ultralytics=={self.SUPPORTED_VERSION}，目前為 {installed}")
        return installed

    # 列出可供訓練使用的 CUDA 裝置名稱與編號。
    @staticmethod
    def available_devices():
        import torch
        return [(f"CUDA {i}: {torch.cuda.get_device_name(i)}", i)
                for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []

    # 依回合計畫啟動偵測模型訓練並回報進度。
    def train(self, config, plan, stop, publish, saved):
        self.version
        import torch
        from ultralytics import YOLO
        from ultralytics.models.yolo.detect import DetectionTrainer
        enabled = config["training"]["augmentation_enabled"]

        # 自訂偵測訓練器以控制資料增強流程。
        class TrainingAdapter(DetectionTrainer):
            # 依訓練設定建立資料集並決定是否套用增強轉換。
            def build_dataset(self, img_path, mode="train", batch=None):
                dataset = super().build_dataset(img_path, mode, batch)
                if mode == "train" and not enabled:
                    # 停用資料增強並重新建立影像轉換流程。
                    dataset.augment = False
                    dataset.transforms = dataset.build_transforms(hyp=self.args)
                return dataset

        from ultralytics.models.yolo.classify import ClassificationTrainer
        from Model.three_stage_dataset import CLASSES, SPLITS

        # 明確指定驗證目錄以免框架在缺少預設目錄時使用測試資料。
        class Classifier(ClassificationTrainer):
            def get_dataset(self):
                folders = {k: Path(self.args.data) / v for k, v in SPLITS.items()}
                return dict(**folders, names=dict(enumerate(CLASSES)), nc=len(CLASSES), channels=3)

            def build_dataset(self, img_path, mode="train", batch=None):
                return super().build_dataset(img_path, mode if enabled else "val", batch)

        classify = plan.get("task") == "classify"
        recovery = plan.get("recovery")
        # 續訓沿用檢查點而新訓練直接載入選單指定的本機權重。
        source = recovery["checkpoint"] if recovery else pretrained_path(config["training"], classify)
        # 將本次實際載入的模型路徑寫入訓練日誌。
        publish({"type": "log", "text": f"載入權重：{source}"})
        if recovery:
            checkpoint = torch.load(source, map_location="cpu", weights_only=False)
            if checkpoint.get("optimizer") is None or checkpoint.get("epoch", -1) < 0:
                raise ValueError("Checkpoint 已移除 optimizer，不能續訓")
            if checkpoint["epoch"] != recovery["epoch"]:
                raise ValueError("Checkpoint epoch 與專案紀錄不符")
            del checkpoint
        # 根據訓練階段決定預期的模型任務。
        task = "classify" if classify else "detect"
        # 直接載入已核對的本機權重。
        model = YOLO(source, task=task)
        # 防止分類與偵測權重因檔名誤植而混用。
        if model.task != task:
            # 指出模型內容與訓練階段不符的檔案。
            raise ValueError(f"權重內容不符合 {task} 任務：{source}")
        # 在每批資料處理後檢查停止要求。
        def cancel(_):
            check_cancel(stop)
        # 核對輸出目錄並在續訓時還原提早停止的判斷狀態。
        def setup(trainer):
            check_cancel(stop)
            if Path(trainer.save_dir).resolve() != Path(plan["train_dir"]).resolve():
                raise RuntimeError("Ultralytics 輸出位置與專案紀錄不同")
            if recovery:
                trainer.stopper.best_epoch = recovery["stopper"]["best_epoch"]
                trainer.stopper.best_fitness = recovery["stopper"]["best_fitness"]
        # 儲存本輪模型與停止條件後回報訓練進度。
        def checkpoint_saved(trainer):
            # 先保存續訓資料以免回報進度時收到取消要求。
            saved(Path(trainer.last), Path(trainer.best), int(trainer.epoch), bool(trainer.stop),
                  {"best_epoch": int(trainer.stopper.best_epoch),
                   "best_fitness": float(trainer.stopper.best_fitness)})
            check_cancel(stop)
            publish({"type": "progress", "run": plan["run"], "runs": config["dataset"]["runs"],
                     "epoch": int(trainer.epoch) + 1, "epochs": int(trainer.epochs)})
        model.add_callback("on_train_start", setup)
        model.add_callback("on_train_batch_end", cancel)
        model.add_callback("on_val_batch_end", cancel)
        model.add_callback("on_model_save", checkpoint_saved)
        settings = config["training"]
        args = {key: settings[key] for key in ("epochs", "optimizer", "patience", "batch", "imgsz")}
        if classify:
            # 分類訓練預設使用 640 像素的影像邊長。
            args["imgsz"] = settings.get("cls_size", 640)
        args.update(data=plan["data_yaml"], project=str(Path(plan["train_dir"]).parent),
                    name=Path(plan["train_dir"]).name, exist_ok=True, save=True, save_period=-1,
                    workers=0, cache=False, seed=plan["seed"], deterministic=True,
                    plots=True, val=True, close_mosaic=0, resume=bool(recovery))
        if settings["device"] is not None:
            args["device"] = settings["device"]
        try:
            check_cancel(stop)
            model.train(trainer=Classifier if classify else TrainingAdapter, **args)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 以最佳權重評估指定的資料子集。
    def evaluate(self, best, config, plan, split, evaluation, stop):
        from ultralytics import YOLO
        model = YOLO(best, task="detect")
        model.add_callback("on_val_batch_end", lambda _: check_cancel(stop))
        args = dict(data=plan["data_yaml"], split=split, imgsz=config["training"]["imgsz"],
                    batch=config["training"]["batch"], workers=0, plots=True,
                    project=str(Path(plan["train_dir"]).parent),
                    name=f"eval_{split}", exist_ok=True, **evaluation)
        if config["training"]["device"] is not None:
            args["device"] = config["training"]["device"]
        try:
            check_cancel(stop)
            from ultralytics.models.yolo.detect import DetectionValidator

            # 對端到端偵測器的輸出再依類別抑制重疊框。
            class Validator(DetectionValidator):
                def postprocess(self, preds):
                    from torchvision.ops import batched_nms

                    results = super().postprocess(preds)
                    if self.end2end:
                        for row in results:
                            keep = batched_nms(row["bboxes"].float(), row["conf"].float(),
                                               row["cls"].long(), self.args.iou)
                            for key in row:
                                row[key] = row[key][keep]
                    return results

            return model.val(validator=Validator, save_txt=True, save_conf=True, **args)
        finally:
            del model
            gc.collect()

    # 逐批輸出驗證集與測試集的分類機率和最高機率類別。
    def class_probabilities(self, plan, config, stop, publish):
        import csv
        from PIL import Image
        from ultralytics import YOLO
        from Model.three_stage_dataset import CLASSES

        model = YOLO(plan["recovery"]["best"], task="classify")
        settings = config["training"]
        batch = settings["batch"]
        accuracy = {}
        for group in ("Valid", "Test"):
            paths = sorted((Path(plan["data_yaml"]) / group).glob("*/*"))
            target = Path(plan["train_dir"]) / f"{group}.csv"
            correct = 0
            with target.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(["file", "truth", "prediction", *CLASSES])
                for start in range(0, len(paths), batch):
                    check_cancel(stop)
                    files = paths[start:start + batch]
                    inputs = []
                    for path in files:
                        with Image.open(path) as image:
                            inputs.append(image.convert("RGB"))
                    # 分類預測沿用訓練時的輸入尺寸。
                    results = model.predict(inputs, imgsz=settings.get("cls_size", 640),
                                            device=settings["device"], verbose=False, save=False)
                    for path, result in zip(files, results):
                        name = CLASSES[result.probs.top1]
                        correct += name == path.parent.name
                        writer.writerow([path.name, path.parent.name, name, *result.probs.data.tolist()])
            accuracy[group] = correct / len(paths)
            publish({"type": "log", "text": f"{group} 分類正確率 {accuracy[group]:.2%}"})
        return accuracy
