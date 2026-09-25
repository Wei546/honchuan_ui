"""Experiment lifecycle: prepare -> train -> evaluate -> Excel -> complete."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
from threading import Event, Lock
from uuid import uuid4

from filelock import FileLock

from Model.training_dataset_model import (
    TrainingDatasetModel, ModelCancelled, check_cancel, digest, save_json,
)
from Model.training_report_model import TrainingReportModel
from Model.yolo_training_backend import UltralyticsTrainingBackend


_PROCESS_TRAINING_LOCK = Lock()


def atomic_copy(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=target.parent, prefix=".checkpoint-")
    try:
        with Path(source).open("rb") as src, os.fdopen(fd, "wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


class YOLOTrainingModelManager:
    def __init__(self, backend=None):
        self.backend = backend or UltralyticsTrainingBackend()
        self.dataset_model = TrainingDatasetModel()
        self.report_model = TrainingReportModel()

    def prepare(self, config, stop_event=None, publish=None):
        """Build all splits and manifest, without loading or training a model."""
        stop = stop_event or Event()
        publish = publish or (lambda _: None)
        config = deepcopy(config)
        if config["output"].get("resume"):
            raise ValueError("prepare 只接受新訓練設定")
        dataset = config["dataset"]
        publish({"type": "status", "text": "檢查影像、標記與重複內容"})
        records = self.dataset_model.inspect(dataset, stop)
        plans = self.dataset_model.split(records, dataset["split_ratio"], dataset["runs"], stop)
        for plan in plans:
            for split in ("val", "test"):
                missing = [name for c, name in enumerate(dataset["class_names"])
                           if not any(records[i]["counts"][c] for i in plan["parts"][split])]
                if missing:
                    publish({"type": "log", "text": f"第 {plan['run']} 回合 {split} 無真值類別：{', '.join(missing)}；指標將標示 N/A"})
        root = Path(dataset["dataset_dir"]).resolve()
        for key in ("project_dir", "results_dir"):
            folder = Path(config["output"][key]).resolve()
            if not folder.is_dir() or folder == root or root in folder.parents:
                raise ValueError("輸出位置須為資料集以外的既有資料夾")
        experiment_id = uuid4().hex
        project = Path(config["output"]["project_dir"]).resolve() / ("project_" + experiment_id)
        results = Path(config["output"]["results_dir"]).resolve() / ("training_" + experiment_id)
        backend_version = self.backend.version
        project.mkdir()
        results.mkdir()
        self.dataset_model.write_lists(project, records, plans, dataset["class_names"])
        manifest_path = project / "experiment.json"
        for plan in plans:
            plan["train_dir"] = str(results / f"run_{plan['run']:02d}" / "train")
            weights = Path(plan["train_dir"]) / "weights"
            weights.mkdir(parents=True)
            save_json(weights / "project_reference.json", {"manifest_path": str(manifest_path)})
        manifest = {"schema": 1, "manifest_path": str(manifest_path), "config": config,
                    "class_source": {"path": str(Path(dataset["classes_path"]).resolve()),
                                     "sha256": digest(dataset["classes_path"])},
                    "results_dir": str(results), "backend_version": backend_version,
                    "records": records, "plans": plans, "rows": [], "state": "prepared",
                    "evaluation": {"conf": 0.001, "iou": 0.7, "max_det": 300, "augment": False}}
        save_json(manifest_path, manifest)
        publish({"type": "log", "text": f"拆分清單已保存：{manifest_path}；未複製影像或標記"})
        return str(manifest_path)

    def run(self, config, stop_event, publish):
        try:
            check_cancel(stop_event)
            if config["output"].get("resume"):
                selected = Path(config["output"]["checkpoint_path"]).resolve()
                reference = json.loads((selected.parent / "project_reference.json").read_text(encoding="utf-8"))
                path = reference["manifest_path"]
            else:
                selected = None
                path = self.prepare(config, stop_event, publish)
            return self.resume_project(path, stop_event, publish, selected)
        except ModelCancelled:
            return {"status": "cancelled"}

    def resume_project(self, manifest_path, stop_event=None, publish=None, selected=None):
        """Also recovers prepared projects that have not saved their first epoch."""
        stop = stop_event or Event()
        publish = publish or (lambda _: None)
        if not _PROCESS_TRAINING_LOCK.acquire(blocking=False):
            raise RuntimeError("同一程序已有訓練工作執行中")
        try:
            with FileLock(str(manifest_path) + ".lock", timeout=0):
                manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
                if manifest.get("schema") != 1 or Path(manifest["manifest_path"]).resolve() != Path(manifest_path).resolve():
                    raise ValueError("不支援的專案格式或專案已移動")
                if manifest["backend_version"] != self.backend.version:
                    raise ValueError("續訓須使用與原專案相同的 Ultralytics 版本")
                self.dataset_model.verify_snapshot(manifest, stop)
                if selected is not None:
                    committed = [Path(p["recovery"]["checkpoint"]).resolve() for p in manifest["plans"] if p.get("recovery")]
                    if selected not in committed:
                        raise ValueError("請選擇 experiment.json 紀錄的最新 resume_0.pt 或 resume_1.pt；不能選 last.pt/best.pt")
                try:
                    return self._execute(manifest, stop, publish)
                except ModelCancelled:
                    manifest["state"] = "stopped"
                    save_json(manifest_path, manifest)
                    return {"status": "cancelled"}
                except Exception as exc:
                    if stop.is_set():
                        manifest["state"] = "stopped"
                        save_json(manifest_path, manifest)
                        return {"status": "cancelled"}
                    manifest["state"] = "failed"
                    manifest["error"] = f"{type(exc).__name__}: {exc}"
                    save_json(manifest_path, manifest)
                    raise
        finally:
            _PROCESS_TRAINING_LOCK.release()

    def _execute(self, manifest, stop, publish):
        config = manifest["config"]
        path = manifest["manifest_path"]
        names = config["dataset"]["class_names"]
        for plan in manifest["plans"]:
            check_cancel(stop)
            if plan["phase"] == "complete":
                continue
            recovery = plan.get("recovery")
            if recovery:
                for key in ("checkpoint", "best"):
                    if digest(recovery[key]) != recovery[key + "_sha256"]:
                        raise ValueError(f"恢復快照損毀：{recovery[key]}")
            if plan["phase"] != "trained":
                if recovery:
                    # A crash may interrupt Ultralytics' own best.pt write.
                    atomic_copy(recovery["best"], Path(plan["train_dir"]) / "weights" / "best.pt")
                publish({"type": "status", "text": f"第 {plan['run']} / {len(manifest['plans'])} 回合訓練"})
                plan["phase"] = "training"
                save_json(path, manifest)
                def saved(last, best, epoch, terminal, stopper):
                    weights = Path(plan["train_dir"]) / "weights"
                    slot = 1 - plan.get("recovery", {}).get("slot", 1)
                    checkpoint_path = weights / f"resume_{slot}.pt"
                    best_path = weights / f"recovery_best_{slot}.pt"
                    # Alternate slots: a failed new write leaves the committed pair intact.
                    atomic_copy(last, checkpoint_path)
                    atomic_copy(best, best_path)
                    plan["recovery"] = {
                        "slot": slot, "checkpoint": str(checkpoint_path), "best": str(best_path),
                        "checkpoint_sha256": digest(checkpoint_path), "best_sha256": digest(best_path),
                        "epoch": epoch, "stopper": stopper,
                    }
                    plan["phase"] = "trained" if terminal else "training"
                    save_json(path, manifest)
                    if not stop.is_set():
                        publish({"type": "log", "text": f"第 {plan['run']} 回合續訓快照：{checkpoint_path}"})
                self.backend.train(config, plan, stop, publish, saved)
                check_cancel(stop)
                if plan["phase"] != "trained":
                    raise RuntimeError("訓練返回但未保存完成 epoch，拒絕宣告成功")
            check_cancel(stop)
            # Re-evaluation replaces rows for this run, making export recovery idempotent.
            new_rows = []
            for split in ("val", "test"):
                publish({"type": "status", "text": f"第 {plan['run']} 回合：評估 {split}"})
                supports = [sum(manifest["records"][i]["counts"][c] for i in plan["parts"][split])
                            for c in range(len(names))]
                metrics = self.backend.evaluate(plan["recovery"]["best"], config, plan, split,
                                                manifest["evaluation"], stop)
                check_cancel(stop)
                new_rows.extend(self.report_model.rows(metrics, names, supports, plan["run"], split))
            manifest["rows"] = [r for r in manifest["rows"] if r["run"] != plan["run"]] + new_rows
            plan["phase"] = "complete"
            save_json(path, manifest)
            publish({"type": "metrics", "rows": deepcopy(manifest["rows"])})
            # Keep a usable partial workbook after each fully evaluated run.
            self.report_model.export(Path(manifest["results_dir"]) / "metrics.xlsx", manifest["rows"], manifest)
        check_cancel(stop)
        excel = self.report_model.export(Path(manifest["results_dir"]) / "metrics.xlsx", manifest["rows"], manifest)
        check_cancel(stop)
        manifest.update(state="completed", excel_path=excel)
        manifest.pop("error", None)
        save_json(path, manifest)
        publish({"type": "metrics", "rows": deepcopy(manifest["rows"])})
        return {"status": "completed", "planned_runs": len(manifest["plans"]),
                "completed_runs": sum(p["phase"] == "complete" for p in manifest["plans"]),
                "excel_path": excel, "results_dir": manifest["results_dir"]}
