"""Per-class and macro metrics, and atomic Excel export."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import math
import os
import tempfile

from openpyxl import Workbook
from openpyxl.styles import Font


class TrainingReportModel:
    METRICS = ("precision", "recall", "f1", "ap50")

    def rows(self, metrics, names, supports, run, split):
        box = metrics.box
        indexes = [int(i) for i in box.ap_class_index]
        per_class = {index: offset for offset, index in enumerate(indexes)}
        rows = []
        for class_id, name in enumerate(names):
            row = {"run": run, "split": split, "class_id": class_id, "class_name": name,
                   "support": supports[class_id], "kind": "class"}
            if supports[class_id] == 0:
                values = (None,) * 4
            elif class_id not in per_class:
                # Ultralytics may leave all arrays empty when there are no true positives.
                values = (0.0,) * 4
            else:
                offset = per_class[class_id]
                p, r, ap = float(box.p[offset]), float(box.r[offset]), float(box.ap50[offset])
                values = (p, r, 2 * p * r / (p + r) if p + r else 0.0, ap)
                if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                    raise ValueError("模型回傳非有限或超出範圍的指標")
            row.update(zip(self.METRICS, values))
            rows.append(row)
        supported = [row for row in rows if row["support"] > 0]
        summary = {"run": run, "split": split, "class_id": None, "class_name": "Macro average",
                   "kind": "macro", "support": sum(supports), "valid_classes": len(supported)}
        summary.update({key: mean(row[key] for row in supported) if supported else None for key in self.METRICS})
        return rows + [summary]

    def export(self, path, rows, manifest):
        workbook = Workbook()
        workbook.remove(workbook.active)
        columns = ["run", "split", "kind", "class_id", "class_name", "support", "valid_classes", *self.METRICS]
        def sheet(title, headers, data):
            ws = workbook.create_sheet(title)
            ws.append(headers)
            for values in data:
                ws.append(values)
                for cell in ws[ws.max_row]:
                    if isinstance(cell.value, str):
                        cell.data_type = "s"  # Class names and paths are text, never formulas.
                    elif isinstance(cell.value, float):
                        cell.number_format = "0.0000"
            for cell in ws[1]:
                cell.font = Font(bold=True)
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for column in ws.columns:
                ws.column_dimensions[column[0].column_letter].width = min(50, max(14, len(str(column[0].value)) + 3))
            return ws
        sheet("PerRun", columns, [[row.get(key) for key in columns] for row in rows])
        groups = defaultdict(list)
        for row in rows:
            groups[(row["split"], row["kind"], row["class_name"])].append(row)
        aggregate = []
        for (split, kind, name), items in groups.items():
            for metric in self.METRICS:
                values = [item[metric] for item in items if item[metric] is not None]
                aggregate.append([split, kind, name, metric, len(values), mean(values) if values else None,
                                  stdev(values) if len(values) > 1 else None])
        sheet("AcrossRuns", ["split", "kind", "class_name", "metric", "n_valid_runs", "mean", "sample_std"], aggregate)
        splits = []
        for plan in manifest["plans"]:
            for split, indexes in plan["parts"].items():
                splits.append([plan["run"], plan["seed"], split, len(indexes), plan["data_yaml"]])
        sheet("Splits", ["run", "seed", "split", "images", "data_yaml"], splits)
        sheet("Definitions", ["key", "value"], [
            ["AP@50", "Per-class AP at IoU 0.50; macro row is mAP@50."],
            ["P/R", "Ultralytics operating point chosen by maximum smoothed mean F1 on each evaluation split."],
            ["F1", "2PR/(P+R) per class; macro F1 averages per-class F1."],
            ["Missing class", "No ground-truth objects: blank (N/A), excluded from macro and across-run means."],
            ["No detections", "Class with ground truth but no detections/true positives: zero."],
            ["Test", "Evaluated after training using best.pt; not used for early stopping or weight selection."],
            ["Comparability", "Different holdout members per run; variability includes both data split and training randomness."],
            ["backend", manifest["backend_version"]],
            ["project", manifest["manifest_path"]],
            ["evaluation", str(manifest["evaluation"])],
        ])
        path = Path(path)
        fd, temp = tempfile.mkstemp(suffix=".xlsx", dir=path.parent)
        os.close(fd)
        try:
            workbook.save(temp)
            with open(temp, "rb") as source:
                os.fsync(source.fileno())
            os.replace(temp, path)
        finally:
            workbook.close()
            if os.path.exists(temp):
                os.unlink(temp)
        return str(path)
