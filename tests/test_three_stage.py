import tempfile
from pathlib import Path
from threading import Event
import unittest

from PIL import Image

from Model.three_stage_dataset import CLASSES, CLS, DET, ROI, SPLITS, build, load_split


# 建立含多框影像與背景的最小測試資料。
def sample(root):
    (root / "images").mkdir()
    (root / "labels").mkdir()
    source = root / "data.yaml"
    source.write_text(f"names: {list(CLASSES)}")
    for i in range(20):
        Image.new("RGB", (80, 80), (i * 12, 80, 100)).save(root / "images" / f"{i}.png")
        label = f"{i % 4} 0.50 0.50 0.50 0.50\n"
        if i == 0:
            label += "0 0.25 0.25 0.25 0.25\n"
        (root / "labels" / f"{i}.txt").write_text(label if i != 19 else "")
    return dict(dataset_dir=str(root), classes_path=str(source), class_names=list(CLASSES),
                runs=2, mode="raw", split_ratio=(7, 1, 2))


class StageTests(unittest.TestCase):
    # 核對兩種比例的來源對應與多回合固定分組。
    def test_split(self):
        for ratio in [(7, 1, 2), (8, 1, 1)]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dataset = sample(root)
                dataset["split_ratio"] = ratio
                build(dataset, Event(), lambda _: None)
                records, plans = load_split(dataset, Event())
                self.assertEqual(dataset["split_counts"], [2 * n for n in ratio])
                self.assertEqual(plans[0]["parts"], plans[1]["parts"])
                self.assertEqual(len(records), 20)
                for group in SPLITS.values():
                    for path in (root / DET / group / "images").iterdir():
                        i = int(path.stem)
                        name = CLASSES[i % 4]
                        self.assertEqual((root / CLS / group / name / path.name).exists(), i != 19)
                        crops = list((root / ROI / group / name).glob(f"{i}__*.png"))
                        self.assertEqual(len(crops), 2 if not i else int(i != 19))
                        if crops:
                            with Image.open(root / ROI / group / name / f"{i}__0001.png") as crop:
                                self.assertEqual(crop.size, (40, 40))
                with self.assertRaises(ValueError):
                    build(dataset, Event(), print)
                path = next((root / ROI / "Train").glob("*/*.png"))
                path.rename(root / ROI / "Test" / path.parent.name / path.name)
                with self.assertRaises(ValueError):
                    load_split(dataset, Event())

    # 確認同學只複製三個目錄時仍能重新匯入並取得原本比例。
    def test_shared_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            dataset = sample(source)
            build(dataset, Event(), lambda _: None)
            for name in (CLS, DET, ROI):
                (source / name).rename(root / name)
            shared = dict(dataset_dir=str(root), runs=1)
            load_split(shared, Event())
            self.assertEqual(shared["split_counts"], [14, 2, 4])
            self.assertEqual(shared["split_ratio"], [7, 1, 2])

    # 驗證報表確實存檔且三階段摘要能由同學重新開啟。
    def test_report(self):
        from openpyxl import load_workbook
        from Model.training_report_model import TrainingReportModel

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.xlsx"
            plan = dict(run=1, parts={}, classification={}, features={"Train": 14, "Test": 4},
                        accuracy={"Test": 0.75})
            manifest = dict(plans=[plan], backend_version="8.4.0", evaluation={}, manifest_path="test")
            result = TrainingReportModel().export(path, [], manifest)
            self.assertEqual(result, str(path))
            book = load_workbook(path)
            self.assertEqual(book["Stages"]["C3"].value, 0.75)
            self.assertEqual(book["Stages"]["D2"].value, 14)
            book.close()

    # 確認同內容異名圖片不能被拆到不同子集。
    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = sample(root)
            images = root / "images"
            (images / "1.png").write_bytes((images / "0.png").read_bytes())
            with self.assertRaises(ValueError):
                build(dataset, Event(), print)
            self.assertFalse((root / DET).exists())
