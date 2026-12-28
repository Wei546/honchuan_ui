import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

# 使用離屏模式讓測試可在沒有顯示器的環境執行。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtGui import QImage
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QFileDialog

from Controller.validation_controller import ValidationController
from Model.validation_model import (
    ValidationModel, MODEL_PATHS, MISSED, EXTRA, NAMES,
    calculate_metrics, confusion_matrix, match_detections,
)
from View.pages.validate_view import ValidateView


# 驗證模型執行順序、標註配對與報表匯出。
class ValidationTest(unittest.TestCase):
    # 讓所有驗證測試共用同一個 Qt 應用程式。
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    # 建立暫存樣本與獨立的驗證頁面。
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.view = ValidateView()
        for key in ("images", "labels"):
            (self.root / key).mkdir()
        (self.root / "images/a.jpg").touch()
        self.label = self.root / "labels/a.txt"
        self.label.write_text("0 .25 .5 .5 1\n1 .75 .5 .5 1")
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.root)):
            self.view.images.choose("images")
        self.calls = []

        # 記錄模型載入順序並為各來源提供固定預測。
        def factory(source):
            self.calls.append(source)
            label = {"yolo26-cls": "dust", "yolo26-det": MISSED, "SVM": "scratch"}[source]
            return lambda path, annotations: [(actual, label) for actual, box in annotations]

        self.controller = ValidationController(self.view, factory)
        self.addCleanup(self.controller.shutdown)

    # 處理 Qt 事件直到背景工作完成或逾時。
    def wait(self):
        for _ in range(300):
            QTest.qWait(10)
            if self.controller.worker is None:
                return
        self.fail("worker timeout")

    # 檢查驗證順序與匯出的矩陣和指標檔案。
    def test_sequence_and_exports(self):
        v = self.view
        self.assertEqual(v.models.mode.count(), 1)
        self.assertEqual(v.models.mode.currentText(), "yolo-cls+yolo-det+SVM")
        self.assertTrue(all(field.isReadOnly() for field in v.models.fields.values()))
        self.assertFalse(v.results.png.isEnabled())
        v.start.click()
        self.wait()
        self.assertEqual(self.calls, ["yolo26-cls", "yolo26-det", "SVM"])
        self.assertEqual(v.results.metrics.item(1, 3).text(), "66.67%")
        for step, label in enumerate(["dust", MISSED, "scratch"]):
            v.results.tabs.setCurrentIndex(step)
            self.assertEqual(v.images.table.item(0, 2).text(), "、".join([label, label]))
            self.assertEqual(v.results.table.columnCount(), 5 if step == 1 else 4)
        for button, filename in [(v.results.png, "matrix.png"), (v.results.export, "metrics.csv")]:
            path = self.root / filename
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                button.click()
        image = QImage(str(self.root / "matrix.png"))
        self.assertEqual((image.width(), image.height()), (2700, 850))
        with path.open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows[1], ["yolo26-cls", "bubble", "50.00%", "0.00%", "0.00%", "0.00%"])
        self.assertEqual(rows[5][1:], ["平均", "75.00%", "12.50%", "25.00%", "16.67%"])
        self.assertEqual([rows[i][0] for i in (5, 10, 15)], self.calls)
        v.images.clear()
        self.assertFalse(v.reports)
        self.assertFalse(v.results.export.isEnabled())

    # 檢查標註檔的解析與錯誤處理。
    def test_annotations(self):
        self.assertEqual(self.view.images.samples[0][1],
                         [("bubble", (0, 0, .5, 1)), ("dust", (.5, 0, 1, 1))])
        for bad in ("4", "0 nan .5 .1 .2", "1 .3", "2\n1", "1 0 0 -1 1"):
            self.label.write_text(bad)
            self.view.images.reload()
            self.assertFalse(self.view.start.isEnabled())
            self.assertIn("a.txt", self.view.status.text())
        self.label.write_text("2")
        self.view.images.reload()
        self.assertEqual(self.view.images.samples[0][1], [("scratch", None)])
        self.label.unlink()
        self.view.images.reload()
        self.assertIn("缺少標記", self.view.status.text())

    # 確認偵測框依位置配對並記錄多餘的預測。
    def test_detection_matching(self):
        annotations = self.view.images.samples[0][1]
        detections = [("dust", (0, 0, .5, 1)), ("bubble", (0, 0, .5, 1))]
        pairs = match_detections(annotations, detections)
        self.assertEqual(pairs, [("bubble", "dust"), ("dust", MISSED), (EXTRA, "bubble")])
        columns, matrix = confusion_matrix(pairs)
        self.assertEqual(columns, [*NAMES, MISSED])
        self.assertEqual(len(matrix), 5)
        self.assertEqual(len(calculate_metrics(matrix)), 5)
        self.assertEqual(calculate_metrics(matrix)[0], (1/3, 0, 0, 0))

    # 確認漏檢樣本會納入混淆矩陣與指標計算。
    def test_missed_detection(self):
        columns, matrix = confusion_matrix([(name, name) for name in NAMES] + [("bubble", MISSED)])
        self.assertEqual(columns, [*NAMES, MISSED])
        self.assertEqual(matrix[0], [1, 0, 0, 0, 1])
        scores = calculate_metrics(matrix)
        self.assertEqual(scores[0], (0.8, 1, 0.5, 2 / 3))
        self.assertAlmostEqual(scores[-1][0], 0.95)

    # 確認取消驗證後的工作狀態。
    def test_cancel(self):
        self.controller.factory = lambda source: lambda p, a: time.sleep(.05) or []
        self.view.start.click()
        self.view.stop.click()
        self.wait()
        self.assertFalse(self.view.reports)
        self.assertTrue(self.view.start.isEnabled())

    # 確認缺少模型權重時會回報錯誤。
    def test_missing_weights(self):
        self.controller.factory = ValidationModel
        with patch.dict(MODEL_PATHS, {"yolo26-cls": Path("missing-cls.pt")}):
            self.view.start.click()
            self.wait()
        self.assertIn("找不到模型", self.view.status.text())
        self.assertFalse(self.view.reports)
