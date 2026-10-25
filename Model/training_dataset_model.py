"""訓練資料集 Model：供既有訓練管理器呼叫。

呼叫流程：
    View（取得畫面輸入）
    → YOLOTrainingController（驗證設定、啟動背景工作）
    → YOLOTrainingModelManager（安排訓練流程）
    → TrainingDatasetModel（檢查資料、拆分索引、寫入清單、驗證快照）

本檔不直接操作畫面，也不啟動執行緒或訓練模型。
資料集位置由 config 傳入；輸出位置由管理器透過 project 傳入。
原始 images、labels 與類別來源檔只讀取，不搬動、不覆寫。

閱讀地圖（保留學習版的編號）：
    A：由 Controller 讀取並驗證類別名稱，本檔不再使用獨立測試設定。
    B：inspect() 檢查資料，回傳 records。
    C：split() 拆分圖片索引，回傳 plans。
    D：write_lists() 寫入清單，直接更新 plans，不回傳結果。
    E：verify_snapshot() 比對檔案指紋；若有差異就拋出例外。

偵錯時可將 step_hint 加入監看式，查看目前小步驟。
step_hint 是區域提示字串，不參與資料運算、不回報畫面，也不寫入實驗紀錄。
停在指定提示的那行時，該行尚未執行；按 F10 後提示才會更新。
進入輔助函式時，提示會切換到該函式；返回後恢復上一層的提示。

本檔沒有獨立測試入口、固定 D 槽路徑或終端機輸出，請由原專案 main.py 啟動。
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

from PIL import Image
import yaml

# 自訂「取消工作」例外；由訓練管理器接住並處理停止流程。
class ModelCancelled(Exception):
    """代表使用者要求停止工作，讓管理器與一般執行錯誤分開處理。"""

    pass

# Event 被設定時拋出例外，讓外層決定如何結束；這不是可恢復的暫停。
def check_cancel(event):
    """檢查共用的停止事件；不在此處存檔或操作畫面。"""
    step_hint = "輔助：檢查停止旗標；未設定就返回，已設定就拋出取消例外。"
    if event.is_set():
        raise ModelCancelled()


def digest(path):
    """計算整份檔案的 SHA-256 指紋；檔名不參與計算。"""
    step_hint = "指紋 1/3：建立 SHA-256 計算器；看 path，確認正在讀哪個檔案。"
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        while True:
            step_hint = "指紋 2/3：分塊讀取檔案；block 為空表示讀完，否則累積計算。"
            block = source.read(1024 * 1024)  # 每次讀取 1 MiB
            if block == b"":                 # 讀到結尾
                break
            value.update(block)
    step_hint = "指紋 3/3：回傳整份檔案的 64 字元指紋，不是檔案內容。"
    return value.hexdigest()


def atomic_write(path, data):
    """先完整寫入暫存檔，再替換正式檔；data 必須是 bytes。"""
    step_hint = "寫檔 1/4：確認目錄並建立暫存檔；path 是正式檔，name 是暫存檔。"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        step_hint = "寫檔 2/4：先把 data 寫入暫存檔，再 flush/fsync 同步到磁碟。"
        with os.fdopen(fd, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        step_hint = "寫檔 3/4：暫存檔已寫好，替換成正式檔案。"
        os.replace(name, path)
    finally:
        step_hint = "寫檔 4/4：清理剩餘暫存檔；成功替換時 name 已不存在。"
        if os.path.exists(name):
            os.unlink(name)


def save_json(path, value):
    """把 Python 字典／清單轉成 JSON 文字，再以 UTF-8 寫入。"""
    step_hint = "JSON：把 value 轉為 JSON／UTF-8 bytes，再交給 atomic_write 寫檔。"
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))


class TrainingDatasetModel:
    """負責資料檢查與拆分；不依賴 Controller、View 或 YOLO。"""

    # 支援的圖片副檔名；比對前先轉成小寫。
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    def inspect(self, config, stop_event):
        """B：檢查原始圖片與標註，建立後續拆分需要的資料表。

        config 是管理器傳入的 config["dataset"]，不是整份介面設定：
            dataset_dir：原始資料夾，內含平面的 images 與 labels。
            class_names：依類別編號排列的類別名稱清單。
            classes_path：Controller 選定的類別來源檔路徑。
        stop_event：由 Controller 的背景工作共用的停止事件。

        回傳 records 清單；每筆包含 image、label、兩份 SHA-256 指紋，
        以及 counts（各類別的標註物件數，不是圖片數）。
        缺少標註或格式不符時拋出例外，由外層回報畫面。
        """
        step_hint = "B1：準備路徑與類別；看 root、names，確認 images/labels 存在。"
        root = Path(config["dataset_dir"]).resolve()
        names = config["class_names"]
        if not names or len(names) != len(set(names)):
            raise ValueError("類別名稱為空或重複")
        for folder_name in ("images", "labels"):
            folder = root / folder_name
            if not folder.is_dir():
                raise FileNotFoundError(f"缺少資料夾：{folder}")
        images = {}   # 圖片名稱 → 圖片路徑
        seen = set()  # 已讀過的圖片指紋
        records = []  # 每張圖片的路徑、標註、指紋及各類物件數
        for image in sorted((root / "images").iterdir()):
            step_hint = "B2：挑選圖片並配對同名標註；看 image、label。"
            check_cancel(stop_event)
            if image.is_dir():
                raise ValueError("目前僅支援平面 images/labels 結構")
            if image.suffix.lower() not in self.EXTENSIONS:
                continue
            key = image.stem.casefold()
            if key in images:
                raise ValueError(f"圖片名稱衝突：{image.name}")
            images[key] = image
            label = root / "labels" / (image.stem + ".txt")
            if not label.is_file():
                raise ValueError(f"缺少標註：{label}")
            if any(c in str(image) for c in ("\n", "\r")):
                raise ValueError("圖片路徑不可含換行字元")
            step_hint = "B3：檢查圖片能否解碼、尺寸是否足夠、JPEG 是否完整。"
            with Image.open(image) as decoded:
                decoded.verify()
            with Image.open(image) as decoded:
                decoded.load()
                if min(decoded.size) < 10:
                    raise ValueError(f"圖片尺寸太小：{image}")
                if decoded.format == "JPEG":
                    with image.open("rb") as stream:
                        stream.seek(-2, 2)
                        if stream.read() != b"\xff\xd9":
                            raise ValueError(f"JPEG 缺少結束標記，請先修復：{image}")
            step_hint = "B4：計算圖片指紋，檢查是否與已讀圖片內容完全相同；看 sha、seen。"
            sha = digest(image)
            if sha in seen:
                raise ValueError(f"偵測到完全相同的圖片內容：{image.name}，請先去除重複")
            seen.add(sha)
            step_hint = "B5：讀取標註，檢查類別與座標，累計各類物件數；看 fields、counts。"
            counts = [0] * len(names)
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                check_cancel(stop_event)
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"不是 Detection 標註：{label}")
                class_id = int(fields[0])
                x, y, w, h = map(float, fields[1:])
                if not (0 <= class_id < len(names) and all(math.isfinite(v) for v in (x, y, w, h))
                        and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"標註數值錯誤：{label}")
                counts[class_id] += 1
            step_hint = "B6：保存這張圖片的檢查結果；執行 append 後看 records[-1]。"
            records.append({"image": str(image), "label": str(label), "image_sha256": sha,
                            "label_sha256": digest(label), "counts": counts})
        step_hint = "B7：反向檢查 labels，找出有標註卻沒有圖片的孤立檔案。"
        classes_file = Path(config["classes_path"]).resolve()
        for label in (root / "labels").iterdir():
            if label.is_dir():
                raise ValueError("目前僅支援平面 labels 結構")
            if label.suffix.lower() == ".txt" and label.resolve() != classes_file:
                if label.stem.casefold() not in images:
                    raise ValueError(f"孤立標註：{label}")
        if not records:
            raise ValueError("沒有可用圖片")
        step_hint = "B8：檢查完成；回傳 records 給訓練管理器，接著進行 C 階段拆分。"
        return records

    def split(self, records, ratio, runs, stop_event, seed=None):
        """C：拆分 records 的索引，不搬動或複製圖片與標註。

        ratio：僅支援 (7, 1, 2) 或 (8, 1, 1)。
        runs：獨立拆分回合數，範圍為 1～5。
        seed：選填的隨機種子；不指定時，採用隨機起始值。

        回傳 plans 清單；每回合包含 run、seed、parts、phase。
        parts 的 train／val／test 都是 records 的索引清單。
        各組成員不可與前一回合或其他既有回合完全相同，
        且訓練集必須包含所有類別。這是重複隨機拆分，不是 K-fold。
        """
        step_hint = "C1：確認比例與回合數，算出三組數量；看 n、a、b。"
        if tuple(ratio) not in ((7, 1, 2), (8, 1, 1)) or not 1 <= runs <= 5:
            raise ValueError("不支援的拆分設定")
        n = len(records)
        a, b = n * ratio[0] // 10, n * ratio[1] // 10
        if min(a, b, n - a - b) <= 0:
            raise ValueError("資料量不足，拆分會產生空集合")
        randomizer = random.Random(seed if seed is not None else random.SystemRandom().getrandbits(64))
        plans = []
        for run in range(1, runs + 1):
            for _ in range(2000):
                check_cancel(stop_event)
                step_hint = "C2：產生本次候選拆分的種子，打亂圖片索引；看 run_seed、indexes。"
                run_seed = randomizer.randrange(2**31)
                indexes = list(range(n))
                random.Random(run_seed).shuffle(indexes)
                step_hint = "C3：依數量切成 train/val/test；parts 裡是索引，還沒寫入檔案。"
                parts = {"train": sorted(indexes[:a]), "val": sorted(indexes[a:a+b]),
                         "test": sorted(indexes[a+b:])}
                step_hint = "C4：三個子集都不能與先前回合完全相同，且 train 必須包含所有類別。"
                # 不合格就 continue，再試下一個候選拆分。
                if any(any(parts[k] == previous["parts"][k] for k in parts) for previous in plans):
                    continue
                if any(sum(records[i]["counts"][c] for i in parts["train"]) == 0
                       for c in range(len(records[0]["counts"]))):
                    continue
                step_hint = "C5：此拆分合格，加入 plans；break 表示這一回合已選好。"
                plans.append({"run": run, "seed": run_seed, "parts": parts, "phase": "pending"})
                break
            else:
                raise ValueError("無法找到各回合不同且 Train 包含所有類別的拆分；請增加資料或減少回合")
        step_hint = "C6：所有回合拆分完成；回傳 plans，原始檔案沒有移動。"
        return plans

    def write_lists(self, project, records, plans, names):
        """D：寫出各回合的圖片路徑清單與 YOLO 資料設定檔。

        project：由管理器建立的實驗專案資料夾。
        records、plans：分別由 inspect()、split() 回傳。
        names：依類別編號排列的名稱清單。

        每個 run_XX 資料夾產生 train.txt、val.txt、test.txt、data.yaml。
        清單內容是原始圖片的絕對路徑，不是框選標註。
        原地更新 plans 中的 data_yaml 與 artifacts，回傳值為 None。
        """
        project = Path(project).resolve()
        for plan in plans:
            step_hint = "D1：準備這回合的輸出位置、YAML 設定及指紋表；看 folder、spec。"
            folder = Path(project) / f"run_{plan['run']:02d}"
            spec = {"path": str(folder), "names": names}
            artifacts = {}
            for split, indexes in plan["parts"].items():
                step_hint = "D2：把這個子集的圖片絕對路徑寫成清單；看 split、indexes、path。"
                path = folder / f"{split}.txt"
                atomic_write(path, ("\n".join(records[i]["image"] for i in indexes) + "\n").encode("utf-8"))
                spec[split] = str(path)
                artifacts[str(path)] = digest(path)
            step_hint = "D3：寫入本回合 data.yaml，讓 YOLO 找到三份清單與類別名稱。"
            data_yaml = folder / "data.yaml"
            atomic_write(data_yaml, yaml.safe_dump(spec, allow_unicode=True, sort_keys=False).encode("utf-8"))
            artifacts[str(data_yaml)] = digest(data_yaml)
            step_hint = "D4：把 YAML 路徑和檔案指紋存回 plan；此方法直接更新原 plans。"
            plan.update(data_yaml=str(data_yaml), artifacts=artifacts)

    def verify_snapshot(self, manifest, stop_event):
        """E：檢查實驗紀錄中的檔案是否仍與準備資料時相同。

        manifest：管理器保存的實驗紀錄，須包含 class_source、records、plans。
        依序檢查類別來源檔、原始圖片與標註、各回合清單與 YAML。
        全部一致時正常結束並回傳 None；不一致時拋出例外。
        此方法只驗證資料快照，不負責檢查模型權重。
        """
        step_hint = "E1：比對類別來源檔指紋；來源可能是 YAML 或類別文字檔。"
        if digest(manifest["class_source"]["path"]) != manifest["class_source"]["sha256"]:
            raise ValueError("類別來源檔已變更，拒絕沿用原訓練")
        step_hint = "E2：逐一比對每張圖片及其標註的指紋；看 record、key。"
        for record in manifest["records"]:
            check_cancel(stop_event)
            for key in ("image", "label"):
                if digest(record[key]) != record[key + "_sha256"]:
                    raise ValueError(f"資料已變更，拒絕沿用原訓練：{record[key]}")
        step_hint = "E3：比對拆分清單與產生的 YAML；全部相同就正常返回。"
        for plan in manifest["plans"]:
            for path, sha in plan["artifacts"].items():
                if digest(path) != sha:
                    raise ValueError(f"拆分清單或 YAML 已變更：{path}")
