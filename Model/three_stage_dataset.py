# 匯入處理檔案路徑的類別。
from pathlib import Path
# 匯入讀取與解析 JSON 資料的模組。
import json
# 匯入提供無條件進位與無條件捨去函式的數學模組。
import math
# 匯入產生隨機亂數種子的模組。
import random
# 匯入複製檔案的系統工具模組。
import shutil
# 匯入建立暫存目錄的模組。
import tempfile

# 匯入開啟與裁切影像的工具。
from PIL import Image
# 匯入輸出 YAML 設定檔的模組。
import yaml

# 匯入資料集模型類別與檢查取消、雜湊計算、儲存 JSON 的工具函式。
from Model.training_dataset_model import TrainingDatasetModel, check_cancel, digest, save_json

# 定義所有瑕疵類別的固定順序元組。
CLASSES = ("bubble", "dust", "scratch", "specks")
# 定義程式內部切分鍵名與資料夾名稱的對應字典。
SPLITS = {"train": "Train", "val": "Valid", "test": "Test"}
# 定義分類任務資料集的資料夾名稱。
CLS = "preform_cls"
# 定義偵測任務資料集的資料夾名稱。
DET = "preform_det"
# 定義瑕疵特徵萃取影像資料集的資料夾名稱。
ROI = "SqueezeNet萃取瑕疵特徵"


# 依標註判定整張影像的唯一類別並保留無框背景供偵測使用。
def image_class(record):
    # 找出標註數量大於零的所有類別索引。
    ids = [i for i, count in enumerate(record["counts"]) if count]
    # 若單張影像同時包含超過一種瑕疵類別則拋出錯誤。
    if len(ids) > 1:
        # 拋出數值錯誤並附上發生衝突的影像路徑。
        raise ValueError(f"單標籤分類無法決定多類別影像的類別：{record['image']}")
    # 有標註時回傳唯一類別名稱否則回傳空值代表背景。
    return CLASSES[ids[0]] if ids else None


# 將每個正規化瑕疵框換算為裁切範圍並限制在原始影像內。
def crops(image, label):
    # 開啟原始影像以讀取尺寸並確保使用後釋放資源。
    with Image.open(image) as source:
        # 取得原始影像的寬度與高度像素。
        width, height = source.size
        # 逐列讀取標註文字檔並從編號一開頭計數。
        for i, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            # 略過空白列以免影響標註解析。
            if not line.strip():
                continue
            # 將每一列拆解為類別編號與四個正規化座標數值。
            category, *values = line.split()
            # 將中心座標與寬高字串轉換為浮點數。
            x, y, w, h = map(float, values)
            # 換算為整數像素裁切框並夾緊於影像邊界內。
            box = (max(0, math.floor((x - w / 2) * width)),
                   max(0, math.floor((y - h / 2) * height)),
                   min(width, math.ceil((x + w / 2) * width)),
                   min(height, math.ceil((y + h / 2) * height)))
            # 逐筆產出類別名稱、輸出檔名與轉為 RGB 的局部裁切影像。
            yield CLASSES[int(category)], f"{image.stem}__{i:04d}.png", source.crop(box).convert("RGB")


# 所有階段僅使用一次分組結果並以暫存目錄避免取消時留下半套資料。
def build(dataset, stop, publish, destination=None):
    # 決定三階段資料集的輸出根目錄路徑。
    root = Path(destination or dataset["dataset_dir"])
    # 定義需要建立的三階段資料夾名稱清單。
    targets = (CLS, DET, ROI)
    # 若目標目錄中已存在任一三階段資料夾則拒絕覆寫。
    if any((root / name).exists() for name in targets):
        # 拋出數值錯誤並提示使用者改用匯入或另選新目錄。
        raise ValueError("已有三階段資料夾，請改用匯入已切分資料或另選新目錄")
    # 建立訓練資料集模型實例以執行檢查與切分。
    model = TrainingDatasetModel()
    # 掃描並驗證來源資料集中的所有影像與標註紀錄。
    records = model.inspect(dataset, stop)
    # 預先檢查每張影像皆符合單標籤分類規則。
    for record in records:
        image_class(record)
    # 固定亂數種子使同一批資料可重現並避免驗證集或測試集只有背景。
    for seed in range(100):
        # 依指定比例與目前亂數種子執行單次資料切分。
        parts = model.split(records, dataset["split_ratio"], 1, stop, seed)[0]["parts"]
        # 若三個切分組別都至少包含一張有瑕疵的影像則採用此分組。
        if all(any(image_class(records[i]) for i in indexes) for indexes in parts.values()):
            break
    else:
        # 嘗試一百組種子後仍無法滿足條件則拋出錯誤。
        raise ValueError("影像不足以建立三組有瑕疵的資料")
    # 在目標根目錄下建立隱藏暫存資料夾以確保寫入具備原子性。
    with tempfile.TemporaryDirectory(dir=root, prefix=".preform-") as temp:
        # 將暫存目錄字串轉為路徑物件。
        base = Path(temp)
        # 依序建立訓練、驗證與測試三個組別的檔案內容。
        for split, indexes in parts.items():
            # 取得目前切分對應的實際資料夾名稱。
            group = SPLITS[split]
            # 通知介面目前正在建立的組別與原圖數量。
            publish({"type": "status", "text": f"建立 {group} 共 {len(indexes)} 張原圖"})
            # 為三個階段建立各自所需的類別或影像與標註子資料夾。
            for stage, folders in ((CLS, CLASSES), (DET, ("images", "labels")), (ROI, CLASSES)):
                for folder in folders:
                    (base / stage / group / folder).mkdir(parents=True)
            # 處理目前組別分配到的每一筆影像紀錄。
            for i in indexes:
                # 每處理一張影像前檢查是否收到取消指令。
                check_cancel(stop)
                # 取得目前索引對應的來源檔案紀錄。
                record = records[i]
                # 先複製偵測用原圖和標註再由同組檔案產生分類影像與局部瑕疵。
                image = base / DET / group / "images" / Path(record["image"]).name
                # 組合偵測標註檔在暫存目錄內的目標路徑。
                label = base / DET / group / "labels" / Path(record["label"]).name
                # 複製原圖與標註檔並逐一驗證雜湊指紋未遭更動。
                for key, dst in (("image", image), ("label", label)):
                    # 取得來源檔案的路徑物件。
                    src = Path(record[key])
                    # 將來源檔案內容複製至暫存目錄。
                    shutil.copyfile(src, dst)
                    # 若複製後的雜湊值與檢查時不符則拋出錯誤。
                    if digest(dst) != record[key + "_sha256"]:
                        # 拋出數值錯誤並指出切分期間變動的來源檔案。
                        raise ValueError(f"切分期間來源已變更：{src}")
                # 判斷該影像的唯一瑕疵類別。
                category = image_class(record)
                # 若影像含有瑕疵類別則同步產生分類影像與局部裁切圖。
                if category:
                    # 將原圖複製至分類階段對應類別的子資料夾。
                    shutil.copyfile(image, base / CLS / group / category / image.name)
                    # 裁切出所有瑕疵區域並儲存至特徵萃取階段的對應類別目錄。
                    for name, filename, patch in crops(image, label):
                        patch.save(base / ROI / group / name / filename)
        # 建立偵測任務所需的類別與各組影像路徑設定字典。
        spec = {"names": list(CLASSES), **{k: f"{v}/images" for k, v in SPLITS.items()}}
        # 將偵測資料集設定寫入暫存目錄的 data.yaml 檔案。
        (base / DET / "data.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
        # 保存相對路徑與指紋供其他電腦核對三階段資料。
        save_json(base / DET / "split.json", {"ratio": dataset["split_ratio"], "files": inventory(base, stop)})
        # 正式搬移資料夾前再次檢查是否收到取消指令。
        check_cancel(stop)
        # 初始化已成功搬移至正式目錄的資料夾名稱清單。
        moved = []
        # 依序將三個暫存資料夾更名搬移至正式根目錄並在失敗時還原。
        try:
            for name in targets:
                # 將暫存資料夾移動至目標位置。
                (base / name).rename(root / name)
                # 記錄已成功移動的資料夾名稱。
                moved.append(name)
        except OSError:
            # 搬移失敗時以反序將已移動的資料夾還原回暫存目錄。
            for name in reversed(moved):
                (root / name).rename(base / name)
            # 重新拋出原始作業系統例外錯誤。
            raise


# 核對每個檔案的分組與內容並拒絕跨組重複的原圖或瑕疵影像。
def inventory(root, stop):
    # 初始化檔案雜湊清單與跨組重複偵測字典。
    files, seen = {}, {}
    # 逐一檢查偵測、分類與特徵萃取三個階段的資料夾。
    for stage in (DET, CLS, ROI):
        # 逐一走訪訓練、驗證與測試三個分組資料夾。
        for group in SPLITS.values():
            # 依任務階段決定應存在的子資料夾名稱集合。
            folders = ("images", "labels") if stage == DET else CLASSES
            # 組合目前階段與組別的資料夾路徑。
            directory = root / stage / group
            # 檢查實際子資料夾名稱是否與預期完全一致。
            if {p.name for p in directory.iterdir() if p.is_dir()} != set(folders):
                # 若目錄結構不符預期則拋出錯誤並標明路徑。
                raise ValueError(f"資料夾結構不符：{directory}")
            # 逐一走訪預期子資料夾中的所有檔案項目。
            for folder in folders:
                for path in (directory / folder).iterdir():
                    # 掃描每個檔案前檢查是否需要取消作業。
                    check_cancel(stop)
                    # 拒絕非一般檔案或符號連結以確保資料夾內容單純。
                    if not path.is_file() or path.is_symlink():
                        # 拋出數值錯誤並標示非預期的項目路徑。
                        raise ValueError(f"資料夾包含非預期項目：{path}")
                    # 計算檔案內容的 SHA-256 雜湊值。
                    sha = digest(path)
                    # 以相對 POSIX 路徑為鍵記錄檔案雜湊值。
                    files[path.relative_to(root).as_posix()] = sha
                    # 若影像雜湊值已出現於其他組別則拋出跨組重複錯誤。
                    if folder != "labels" and seen.setdefault(sha, group) != group:
                        # 拋出數值錯誤並指出跨組重複的影像檔案。
                        raise ValueError(f"發現跨組重複影像：{path}")
    # 回傳所有檔案的相對路徑與雜湊值對照字典。
    return files


# 直接沿用匯入時的分組並讓每次訓練只改變模型亂數種子。
def load_split(dataset, stop):
    # 取得匯入資料集的根目錄路徑。
    root = Path(dataset["dataset_dir"])
    # 指定切分清單索引檔的完整路徑。
    index = root / DET / "split.json"
    # 讀取並解析切分清單中的 JSON 內容。
    manifest = json.loads(index.read_text(encoding="utf-8"))
    # 重新盤點整個三階段資料夾的檔案與雜湊值。
    files = inventory(root, stop)
    # 驗證目前磁碟上的檔案清單是否與切分紀錄完全相符。
    if files != manifest["files"]:
        # 若內容不一致則拋出錯誤提醒使用者檢查檔案異動。
        raise ValueError("三階段資料與切分清單不符，請檢查遺漏、移動或修改的檔案")
    # 將切分清單內記錄的分割比例寫回資料集設定。
    dataset["split_ratio"] = manifest["ratio"]
    # 記錄切分清單本身的雜湊值以供稽核追蹤。
    dataset["split_sha256"] = digest(index)
    # 初始化完整影像紀錄清單與各組索引對照字典。
    records, parts = [], {}
    # 依切分清單重建訓練、驗證與測試各組的紀錄與索引。
    for key, group in SPLITS.items():
        # 組合偵測階段中目前組別的資料夾路徑。
        folder = root / DET / group
        # 初始化存放目前組別影像索引的清單。
        indexes = []
        # 依檔名排序走訪目前組別的所有偵測影像。
        for image in sorted((folder / "images").iterdir()):
            # 讀取每張影像前檢查取消狀態。
            check_cancel(stop)
            # 推導對應標註文字檔的路徑。
            label = folder / "labels" / (image.stem + ".txt")
            # 初始化各類別標註數量的計數清單。
            counts = [0] * len(CLASSES)
            # 逐列讀取標註檔並累計各瑕疵類別出現次數。
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    counts[int(line.split()[0])] += 1
            # 將新加入紀錄的索引位置存入目前組別清單。
            indexes.append(len(records))
            # 新增包含路徑、類別計數與雜湊值的影像紀錄字典。
            records.append({"image": str(image), "label": str(label), "counts": counts,
                            "image_sha256": files[image.relative_to(root).as_posix()],
                            "label_sha256": files[label.relative_to(root).as_posix()]})
        # 將目前組別的所有影像索引存入切分字典。
        parts[key] = indexes
    # 記錄各組別的影像數量統計清單。
    dataset["split_counts"] = [len(v) for v in parts.values()]
    # 記錄資料集總影像張數。
    dataset["image_count"] = len(records)
    # 依照訓練次數建立共用相同分組但亂數種子獨立的執行計畫清單。
    plans = [{"run": i, "parts": parts, "phase": "pending", "seed": random.randrange(2**31)}
             for i in range(1, dataset["runs"] + 1)]
    # 回傳重建完成的影像紀錄清單與訓練計畫清單。
    return records, plans