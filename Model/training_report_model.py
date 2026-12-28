# 模組文件字串說明此程式提供單類別與宏平均指標計算及原子化匯出 Excel 功能。
"""Per-class and macro metrics, and atomic Excel export."""
# 從 collections 模組匯入 defaultdict 用於建立預設為串列的字典。
from collections import defaultdict
# 從 pathlib 模組匯入 Path 類別用於處理檔案路徑。
from pathlib import Path
# 從 statistics 模組匯入 mean 與 stdev 函式用於計算平均數與樣本標準差。
from statistics import mean, stdev
# 匯入 math 模組用於檢查數值是否為有限浮點數。
import math
# 匯入 os 模組用於執行檔案系統同步與替換操作。
import os
# 匯入 tempfile 模組用於安全建立暫存檔案。
import tempfile

# 從 openpyxl 套件匯入 Workbook 類別用於建立 Excel 活頁簿。
from openpyxl import Workbook
# 從 openpyxl.styles 模組匯入 Font 類別用於設定儲存格字型樣式。
from openpyxl.styles import Font


# 定義整理各訓練回合評估指標並匯出 Excel 報表的類別。
class TrainingReportModel:
    # 定義報表中要記錄的四項評估指標名稱元組。
    METRICS = ("precision", "recall", "f1", "ap50")

    # 定義依類別整理評估結果並計算各指標宏平均的方法。
    def rows(self, metrics, names, supports, run, split):
        # 取得評估指標物件中的邊界框評估結果。
        box = metrics.box
        # 將有計算平均精確率的類別索引轉換為整數串列。
        indexes = [int(i) for i in box.ap_class_index]
        # 建立類別編號對應至結果陣列偏移位置的對照字典。
        per_class = {index: offset for offset, index in enumerate(indexes)}
        # 初始化存放各類別指標資料列的串列。
        rows = []
        # 依序走訪所有類別編號與對應名稱。
        for class_id, name in enumerate(names):
            # 建立包含回合資訊、類別名稱與真實樣本數的基本資料列字典。
            row = {"run": run, "split": split, "class_id": class_id, "class_name": name,
                   "support": supports[class_id], "kind": "class"}
            # 若該類別在資料集中沒有真實樣本則將四項指標設為空值。
            if supports[class_id] == 0:
                values = (None,) * 4
            # 若該類別有真實樣本但未被模型偵測到則將四項指標設為零。
            elif class_id not in per_class:
                values = (0.0,) * 4
            # 若該類別有評估數據則從結果陣列取出並計算各項指標。
            else:
                # 取得該類別在評估結果陣列中的對應索引位置。
                offset = per_class[class_id]
                # 取出精確率、召回率與 AP50 數值並轉為浮點數。
                p, r, ap = float(box.p[offset]), float(box.r[offset]), float(box.ap50[offset])
                # 組合精確率、召回率、F1 分數與 AP50 的數值元組。
                values = (p, r, 2 * p * r / (p + r) if p + r else 0.0, ap)
                # 檢查計算出的指標是否皆為有限且介於零到一之間的合法數值。
                if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                    # 若指標數值異常則拋出數值錯誤。
                    raise ValueError("模型回傳非有限或超出範圍的指標")
            # 將四項指標的鍵值對更新至目前類別的資料列字典中。
            row.update(zip(self.METRICS, values))
            # 將填寫完成的類別資料列加入結果串列。
            rows.append(row)
        # 篩選出真實樣本數大於零的有效類別資料列。
        supported = [row for row in rows if row["support"] > 0]
        # 建立記錄宏平均摘要資訊的資料列字典。
        summary = {"run": run, "split": split, "class_id": None, "class_name": "Macro average",
                   "kind": "macro", "support": sum(supports), "valid_classes": len(supported)}
        # 針對每項指標計算所有有效類別的算術平均值並更新至摘要字典。
        summary.update({key: mean(row[key] for row in supported) if supported else None for key in self.METRICS})
        # 回傳包含所有單類別資料列與最後一筆宏平均資料列的完整串列。
        return rows + [summary]

    # 定義將評估指標與專案設定寫入 Excel 檔案的原子化匯出方法。
    def export(self, path, rows, manifest):
        # 建立一個新的 Excel 活頁簿實例。
        workbook = Workbook()
        # 移除活頁簿建立時自動產生的預設空白工作表。
        workbook.remove(workbook.active)
        # 定義單回合報表工作表的完整欄位名稱串列。
        columns = ["run", "split", "kind", "class_id", "class_name", "support", "valid_classes", *self.METRICS]
        # 定義建立單一工作表並套用格式設定的內部輔助函式。
        def sheet(title, headers, data):
            # 在活頁簿中新增指定名稱的工作表。
            ws = workbook.create_sheet(title)
            # 將標題列寫入工作表的第一列。
            ws.append(headers)
            # 依序走訪每一筆資料列並寫入工作表。
            for values in data:
                # 將目前資料列的數值附加到工作表末端。
                ws.append(values)
                # 走訪剛寫入那一列的每一個儲存格以設定資料型別與格式。
                for cell in ws[ws.max_row]:
                    # 若儲存格內容為字串則強制設為純文字型別避免被解析為公式。
                    if isinstance(cell.value, str):
                        cell.data_type = "s"
                    # 若儲存格內容為浮點數則設定顯示到小數點後四位的格式。
                    elif isinstance(cell.value, float):
                        cell.number_format = "0.0000"
            # 將第一列標題列的所有儲存格字型設為粗體。
            for cell in ws[1]:
                cell.font = Font(bold=True)
            # 凍結工作表的第一列以便捲動時保留標題列。
            ws.freeze_panes = "A2"
            # 為工作表的所有資料範圍啟用自動篩選功能。
            ws.auto_filter.ref = ws.dimensions
            # 依序走訪工作表的每一欄以自動調整適當欄寬。
            for column in ws.columns:
                # 根據標題文字長度計算並設定限制在 14 到 50 之間的欄位寬度。
                ws.column_dimensions[column[0].column_letter].width = min(50, max(14, len(str(column[0].value)) + 3))
            # 回傳建立並設定完成的工作表物件。
            return ws
        # 建立 PerRun 工作表並寫入所有回合與類別的詳細指標數據。
        sheet("PerRun", columns, [[row.get(key) for key in columns] for row in rows])
        # 初始化依照資料集分割、類型與類別名稱分組的字典。
        groups = defaultdict(list)
        # 走訪所有資料列並將相同分組條件的資料歸類在一起。
        for row in rows:
            groups[(row["split"], row["kind"], row["class_name"])].append(row)
        # 初始化存放跨回合統計彙整結果的串列。
        aggregate = []
        # 依序走訪每一個分組及其包含的所有回合資料。
        for (split, kind, name), items in groups.items():
            # 針對四項評估指標分別計算跨回合的平均值與標準差。
            for metric in self.METRICS:
                # 篩選出該指標非空值的有效數值串列。
                values = [item[metric] for item in items if item[metric] is not None]
                # 計算有效回合數、平均數與樣本標準差並加入彙整串列。
                aggregate.append([split, kind, name, metric, len(values), mean(values) if values else None,
                                  stdev(values) if len(values) > 1 else None])
        # 建立 AcrossRuns 工作表並寫入跨回合平均與標準差統計表。
        sheet("AcrossRuns", ["split", "kind", "class_name", "metric", "n_valid_runs", "mean", "sample_std"], aggregate)
        # 初始化存放各回合資料集切分明細的串列。
        splits = []
        # 走訪專案設定檔中的每一個訓練計畫項目。
        for plan in manifest["plans"]:
            # 走訪該訓練計畫中各資料集分割與對應的圖片索引串列。
            for split, indexes in plan["parts"].items():
                # 記錄回合編號、隨機種子、分割名稱、圖片數量與設定檔路徑。
                splits.append([plan["run"], plan["seed"], split, len(indexes), plan["data_yaml"]])
        # 建立 Splits 工作表並寫入各回合的資料集切分數量統計。
        sheet("Splits", ["run", "seed", "split", "images", "data_yaml"], splits)
        # 建立 Definitions 工作表並寫入各項指標定義與專案版本資訊。
        sheet("Definitions", ["key", "value"], [
            # 說明 AP@50 指標的定義與宏平均對應關係。
            ["AP@50", "Per-class AP at IoU 0.50; macro row is mAP@50."],
            # 說明精確率與召回率操作點的選取方式。
            ["P/R", "Ultralytics operating point chosen by maximum smoothed mean F1 on each evaluation split."],
            # 說明單類別與宏平均 F1 分數的計算公式。
            ["F1", "2PR/(P+R) per class; macro F1 averages per-class F1."],
            # 說明缺乏真實標註樣本類別在報表中的處理方式。
            ["Missing class", "No ground-truth objects: blank (N/A), excluded from macro and across-run means."],
            # 說明有真實標註但完全未被偵測到時的指標計分規則。
            ["No detections", "Class with ground truth but no detections/true positives: zero."],
            # 說明測試集僅在訓練結束後使用最佳權重進行評估。
            ["Test", "Evaluated after training using best.pt; not used for early stopping or weight selection."],
            # 說明固定分組與不同訓練種子的比較條件。
            ["Comparability", "Fixed splits with independent training seeds."
             if "classification" in manifest["plans"][0] else "Independent splits."],
            # 記錄後端框架與執行環境的版本資訊。
            ["backend", manifest["backend_version"]],
            # 記錄專案設定清單檔案的路徑。
            ["project", manifest["manifest_path"]],
            # 記錄本次評估設定參數的字串內容。
            ["evaluation", str(manifest["evaluation"])],
        ])
        # 彙整每回合的分類正確率與各組特徵數量。
        summary = []
        for plan in manifest["plans"]:
            for group, count in plan.get("features", {}).items():
                summary.append([plan["run"], group, plan["accuracy"].get(group), count, 512])
        if summary:
            sheet("Stages", ["run", "split", "top1_accuracy", "ROI_count", "dimensions"], summary)
        # 完整寫入暫存檔後才替換上一份報表。
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as stream:
            temp = Path(stream.name)
        try:
            workbook.save(temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        return str(path)
