"""Version-bounded Ultralytics adapter; no Qt or Controller imports."""
import gc
from importlib.metadata import version
from pathlib import Path

from Model.training_dataset_model import check_cancel


class UltralyticsTrainingBackend:
    SUPPORTED_VERSION = "8.4.0"

    @property
    def version(self):
        installed = version("ultralytics")
        if installed != self.SUPPORTED_VERSION:
            raise RuntimeError(f"本批適配 ultralytics=={self.SUPPORTED_VERSION}，目前為 {installed}")
        return installed

    @staticmethod
    def available_devices():
        import torch
        return [(f"CUDA {i}: {torch.cuda.get_device_name(i)}", i)
                for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []

    def train(self, config, plan, stop, publish, saved):
        self.version
        import torch
        from ultralytics import YOLO
        from ultralytics.models.yolo.detect import DetectionTrainer
        enabled = config["training"]["augmentation_enabled"]

        class TrainingAdapter(DetectionTrainer):
            def build_dataset(self, img_path, mode="train", batch=None):
                dataset = super().build_dataset(img_path, mode, batch)
                if mode == "train" and not enabled:
                    # Rebuild the non-augmenting pipeline, including disabling Albumentations.
                    dataset.augment = False
                    dataset.transforms = dataset.build_transforms(hyp=self.args)
                return dataset

        recovery = plan.get("recovery")
        source = recovery["checkpoint"] if recovery else config["training"]["model"]
        if recovery:
            checkpoint = torch.load(source, map_location="cpu", weights_only=False)
            if checkpoint.get("optimizer") is None or checkpoint.get("epoch", -1) < 0:
                raise ValueError("Checkpoint 已移除 optimizer，不能續訓")
            if checkpoint["epoch"] != recovery["epoch"]:
                raise ValueError("Checkpoint epoch 與專案紀錄不符")
            del checkpoint
        model = YOLO(source, task="detect")
        def cancel(_):
            check_cancel(stop)
        def setup(trainer):
            check_cancel(stop)
            if Path(trainer.save_dir).resolve() != Path(plan["train_dir"]).resolve():
                raise RuntimeError("Ultralytics 輸出位置與專案紀錄不同")
            if recovery:
                trainer.stopper.best_epoch = recovery["stopper"]["best_epoch"]
                trainer.stopper.best_fitness = recovery["stopper"]["best_fitness"]
        def checkpoint_saved(trainer):
            # Commit a durable checkpoint before publishing, which can raise on cancellation.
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
        args.update(data=plan["data_yaml"], project=str(Path(plan["train_dir"]).parent),
                    name=Path(plan["train_dir"]).name, exist_ok=True, save=True, save_period=-1,
                    workers=0, cache=False, seed=plan["seed"], deterministic=True,
                    plots=True, val=True, close_mosaic=0, resume=bool(recovery))
        if settings["device"] is not None:
            args["device"] = settings["device"]
        try:
            check_cancel(stop)
            model.train(trainer=TrainingAdapter, **args)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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
            return model.val(**args)
        finally:
            del model
            gc.collect()
