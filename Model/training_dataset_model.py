# 模組文件字串說明此程式為訓練資料集管理模型並詳述呼叫流程與功能規範。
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
# 匯入 hashlib 模組用於計算 SHA-256 檔案雜湊值。
import hashlib
# 匯入 json 模組用於序列化與輸出 JSON 格式資料。
import json
# 匯入 math 模組用於檢查浮點數是否為有限數值。
import math
# 匯入 os 模組用於執行檔案系統同步與替換作業。
import os
# 從 pathlib 模組匯入 Path 類別用於處理檔案與目錄路徑。
from pathlib import Path
# 匯入 random 模組用於產生隨機種子與打亂資料索引。
import random
# 匯入 tempfile 模組用於安全建立暫存檔案。
import tempfile

# 從 Pillow 套件匯入 Image 模組用於驗證與讀取圖片資訊。
from PIL import Image
# 匯入 yaml 套件用於生成 YOLO 資料集設定檔。
import yaml

# 定義當使用者要求中止背景任務時所拋出的自訂例外類別。
class ModelCancelled(Exception):
    # 類別文件字串說明此例外用於區分使用者主動取消與一般執行錯誤。
    """代表使用者要求停止工作，讓管理器與一般執行錯誤分開處理。"""

    # 繼承內建例外類別無需額外實作內容。
    pass

# 定義檢查停止事件旗標並在觸發時拋出取消例外的函式。
def check_cancel(event):
    # 函式文件字串說明僅檢查共用停止事件而不負責存檔或更新畫面。
    """檢查共用的停止事件；不在此處存檔或操作畫面。"""
    # 設定偵錯提示字串說明目前正在檢查停止旗標。
    step_hint = "輔助：檢查停止旗標；未設定就返回，已設定就拋出取消例外。"
    # 若停止事件已被設定則拋出 ModelCancelled 例外。
    if event.is_set():
        raise ModelCancelled()


# 定義分段讀取檔案並計算完整 SHA-256 雜湊指紋的函式。
def digest(path):
    # 函式文件字串說明只根據檔案二進位內容計算指紋而不包含檔名。
    """計算整份檔案的 SHA-256 指紋；檔名不參與計算。"""
    # 設定偵錯提示字串說明即將建立 SHA-256 計算器。
    step_hint = "指紋 1/3：建立 SHA-256 計算器；看 path，確認正在讀哪個檔案。"
    # 初始化 SHA-256 雜湊運算物件。
    value = hashlib.sha256()
    # 以二進位讀取模式開啟指定路徑的檔案。
    with Path(path).open("rb") as source:
        # 進入無窮迴圈直到讀取完整份檔案為止。
        while True:
            # 設定偵錯提示字串說明正在分塊讀取檔案內容。
            step_hint = "指紋 2/3：分塊讀取檔案；block 為空表示讀完，否則累積計算。"
            # 每次從檔案讀取 1 MiB 大小的位元組區塊以控制記憶體用量。
            block = source.read(1024 * 1024)
            # 若讀取到的位元組區塊為空代表已抵達檔案結尾則跳出迴圈。
            if block == b"":
                break
            # 將讀取到的資料區塊更新至雜湊計算器中。
            value.update(block)
    # 設定偵錯提示字串說明即將回傳最終的雜湊指紋字串。
    step_hint = "指紋 3/3：回傳整份檔案的 64 字元指紋，不是檔案內容。"
    # 回傳十六進位格式的 64 字元 SHA-256 雜湊字串。
    return value.hexdigest()


# 定義透過暫存檔與磁碟同步機制原子化寫入檔案的函式。
def atomic_write(path, data):
    # 函式文件字串說明必須傳入位元組資料並先寫入暫存檔再覆蓋正式檔。
    """先完整寫入暫存檔，再替換正式檔；data 必須是 bytes。"""
    # 設定偵錯提示字串說明正在確認目錄並建立暫存檔案。
    step_hint = "寫檔 1/4：確認目錄並建立暫存檔；path 是正式檔，name 是暫存檔。"
    # 將目標檔案路徑轉換為 Path 物件。
    path = Path(path)
    # 若目標檔案的父目錄不存在則遞迴建立所有必要目錄。
    path.parent.mkdir(parents=True, exist_ok=True)
    # 在目標同層目錄下建立具前綴的暫存檔並取得檔案描述子與路徑。
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    # 嘗試將資料寫入暫存檔並原子替換為正式檔案。
    try:
        # 設定偵錯提示字串說明正在將資料寫入暫存檔並同步至磁碟。
        step_hint = "寫檔 2/4：先把 data 寫入暫存檔，再 flush/fsync 同步到磁碟。"
        # 將低階檔案描述子包裝為二進位寫入串流物件。
        with os.fdopen(fd, "wb") as output:
            # 將位元組資料寫入暫存檔案中。
            output.write(data)
            # 強制清空 Python 內部寫入緩衝區。
            output.flush()
            # 強制作業系統將緩衝區資料完整寫入實體儲存裝置。
            os.fsync(output.fileno())
        # 設定偵錯提示字串說明即將以暫存檔覆蓋正式檔案。
        step_hint = "寫檔 3/4：暫存檔已寫好，替換成正式檔案。"
        # 以原子操作將暫存檔案重新命名並替換正式目標檔案。
        os.replace(name, path)
    # 無論寫入或替換是否成功皆執行暫存檔清理步驟。
    finally:
        # 設定偵錯提示字串說明正在清理可能殘留的暫存檔案。
        step_hint = "寫檔 4/4：清理剩餘暫存檔；成功替換時 name 已不存在。"
        # 若暫存檔案仍然存在於檔案系統中則將其刪除。
        if os.path.exists(name):
            os.unlink(name)


# 定義將 Python 物件序列化為格式化 JSON 並安全寫入檔案的函式。
def save_json(path, value):
    # 函式文件字串說明將字典或清單轉換為 UTF-8 編碼的 JSON 並呼叫原子寫檔。
    """把 Python 字典／清單轉成 JSON 文字，再以 UTF-8 寫入。"""
    # 設定偵錯提示字串說明正在轉換 JSON 並交由 atomic_write 寫入。
    step_hint = "JSON：把 value 轉為 JSON／UTF-8 bytes，再交給 atomic_write 寫檔。"
    # 將物件轉為保留非 ASCII 字元且禁止 NaN 的縮排 JSON 位元組並寫入檔案。
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))


# 定義負責訓練資料檢查、索引拆分、清單生成與快照驗證的模型類別。
class TrainingDatasetModel:
    # 類別文件字串說明此類別獨立於控制器、介面與 YOLO 套件之外。
    """負責資料檢查與拆分；不依賴 Controller、View 或 YOLO。"""

    # 定義系統支援讀取的小寫圖片副檔名集合。
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    # 定義全面檢查原始圖片與標註檔案並建立樣本紀錄的方法。
    def inspect(self, config, stop_event):
        # 方法文件字串說明輸入參數結構、回傳紀錄欄位與例外處理規範。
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
        # 設定偵錯提示字串說明正在初始化目錄路徑與驗證類別名稱設定。
        step_hint = "B1：準備路徑與類別；看 root、names，確認 images/labels 存在。"
        # 取得資料集根目錄的絕對正規化路徑物件。
        root = Path(config["dataset_dir"]).resolve()
        # 從設定字典中取得依編號排列的類別名稱清單。
        names = config["class_names"]
        # 檢查類別名稱清單是否為空或包含重複名稱。
        if not names or len(names) != len(set(names)):
            raise ValueError("類別名稱為空或重複")
        # 依序檢查根目錄下的 images 與 labels 子資料夾是否存在。
        for folder_name in ("images", "labels"):
            # 組合子資料夾完整路徑。
            folder = root / folder_name
            # 若子資料夾不存在則拋出找不到檔案錯誤。
            if not folder.is_dir():
                raise FileNotFoundError(f"缺少資料夾：{folder}")
        # 初始化以不分大小寫檔名為鍵的圖片路徑對照字典。
        images = {}
        # 初始化記錄已檢查圖片雜湊指紋的集合以偵測重複圖片。
        seen = set()
        pixels = set()
        # 初始化存放所有合格樣本資訊紀錄的串列。
        records = []
        # 依檔名排序走訪 images 資料夾中的所有項目。
        for image in sorted((root / "images").iterdir()):
            # 設定偵錯提示字串說明正在篩選圖片並尋找對應標註檔。
            step_hint = "B2：挑選圖片並配對同名標註；看 image、label。"
            # 檢查使用者是否已觸發取消工作事件。
            check_cancel(stop_event)
            # 若遇到子資料夾則拋出僅支援平面目錄結構的數值錯誤。
            if image.is_dir():
                raise ValueError("目前僅支援平面 images/labels 結構")
            # 若檔案副檔名不在支援的圖片格式集合中則略過不處理。
            if image.suffix.lower() not in self.EXTENSIONS:
                continue
            # 將不含副檔名的主檔名轉為不分大小寫格式作為比對鍵值。
            key = image.stem.casefold()
            # 若已有相同主檔名的圖片存在則拋出名稱衝突錯誤。
            if key in images:
                raise ValueError(f"圖片名稱衝突：{image.name}")
            # 將目前圖片路徑記錄至圖片對照字典中。
            images[key] = image
            # 組合對應的同名標註文字檔路徑。
            label = root / "labels" / (image.stem + ".txt")
            # 若對應的標註檔案不存在則拋出缺少標註錯誤。
            if not label.is_file():
                raise ValueError(f"缺少標註：{label}")
            # 檢查圖片路徑字串中是否含有換行符號以免破壞後續清單格式。
            if any(c in str(image) for c in ("\n", "\r")):
                raise ValueError("圖片路徑不可含換行字元")
            # 設定偵錯提示字串說明正在驗證圖片檔案完整性與尺寸。
            step_hint = "B3：檢查圖片能否解碼、尺寸是否足夠、JPEG 是否完整。"
            # 開啟圖片並執行檔頭與結構完整性驗證。
            with Image.open(image) as decoded:
                decoded.verify()
            # 重新開啟圖片以實際載入像素資料並檢查尺寸與格式。
            with Image.open(image) as decoded:
                # 強制載入完整影像資料以確保沒有損毀的影像區塊。
                decoded.load()
                # 忽略附加資訊以找出像素相同但檔案指紋不同的原圖。
                signature = (decoded.size, hashlib.sha256(decoded.convert("RGB").tobytes()).digest())
                if signature in pixels:
                    raise ValueError(f"偵測到重複影像像素：{image.name}")
                pixels.add(signature)
                # 檢查圖片最短邊是否小於 10 像素。
                if min(decoded.size) < 10:
                    raise ValueError(f"圖片尺寸太小：{image}")
                # 若圖片為 JPEG 格式則額外檢查檔案結尾標記是否完整。
                if decoded.format == "JPEG":
                    # 以二進位讀取模式開啟 JPEG 檔案。
                    with image.open("rb") as stream:
                        # 將讀取指標移動至檔案倒數第二個位元組。
                        stream.seek(-2, 2)
                        # 檢查最後兩個位元組是否為標準的 JPEG EOI 結束標記。
                        if stream.read() != b"\xff\xd9":
                            raise ValueError(f"JPEG 缺少結束標記，請先修復：{image}")
            # 設定偵錯提示字串說明正在計算圖片指紋並比對是否重複。
            step_hint = "B4：計算圖片指紋，檢查是否與已讀圖片內容完全相同；看 sha、seen。"
            # 計算目前圖片檔案的 SHA-256 雜湊指紋。
            sha = digest(image)
            # 若該雜湊指紋已存在於集合中代表發現完全重複的圖片內容。
            if sha in seen:
                raise ValueError(f"偵測到完全相同的圖片內容：{image.name}，請先去除重複")
            # 將新圖片的雜湊指紋加入已見集合中。
            seen.add(sha)
            # 設定偵錯提示字串說明正在解析標註檔案並統計各類別物件數。
            step_hint = "B5：讀取標註，檢查類別與座標，累計各類物件數；看 fields、counts。"
            # 初始化長度等於類別總數的物件數量統計串列。
            counts = [0] * len(names)
            # 讀取標註檔所有文字行並逐行檢查格式與數值。
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                # 在解析每行標註前再次檢查取消事件。
                check_cancel(stop_event)
                # 若該行為空白行則略過不處理。
                if not line.strip():
                    continue
                # 依空白字元分割標註行為欄位串列。
                fields = line.split()
                # 若欄位數量不等於 5 則拋出非物件偵測標註格式錯誤。
                if len(fields) != 5:
                    raise ValueError(f"不是 Detection 標註：{label}")
                # 將第一個欄位轉換為整數類別編號。
                class_id = int(fields[0])
                # 將後方四個欄位轉換為浮點數正規化中心座標與寬高。
                x, y, w, h = map(float, fields[1:])
                # 檢查類別編號是否合法且四個座標數值皆為有限且落在合法區間內。
                if not (0 <= class_id < len(names) and all(math.isfinite(v) for v in (x, y, w, h))
                        and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"標註數值錯誤：{label}")
                # 累加該類別在本張圖片中的標註物件數量。
                counts[class_id] += 1
            # 設定偵錯提示字串說明正在儲存目前圖片的完整檢查紀錄。
            step_hint = "B6：保存這張圖片的檢查結果；執行 append 後看 records[-1]。"
            # 將圖片路徑、標註路徑、兩者指紋與類別物件統計加入紀錄串列。
            records.append({"image": str(image), "label": str(label), "image_sha256": sha,
                            "label_sha256": digest(label), "counts": counts})
        # 設定偵錯提示字串說明正在反向檢查是否有缺乏對應圖片的孤立標註檔。
        step_hint = "B7：反向檢查 labels，找出有標註卻沒有圖片的孤立檔案。"
        # 取得類別定義來源檔案的絕對正規化路徑。
        classes_file = Path(config["classes_path"]).resolve()
        # 走訪 labels 資料夾中的所有項目進行反向核對。
        for label in (root / "labels").iterdir():
            # 若 labels 目錄內包含子資料夾則拋出不支援巢狀結構的錯誤。
            if label.is_dir():
                raise ValueError("目前僅支援平面 labels 結構")
            # 若為一般文字檔且不是指定的類別來源檔則檢查是否有對應圖片。
            if label.suffix.lower() == ".txt" and label.resolve() != classes_file:
                # 若標註檔主檔名不在已收集的圖片鍵值中則拋出孤立標註錯誤。
                if label.stem.casefold() not in images:
                    raise ValueError(f"孤立標註：{label}")
        # 若整個資料夾中沒有任何有效圖片紀錄則拋出錯誤。
        if not records:
            raise ValueError("沒有可用圖片")
        # 設定偵錯提示字串說明資料檢查全部完成並準備回傳紀錄。
        step_hint = "B8：檢查完成；回傳 records 給訓練管理器，接著進行 C 階段拆分。"
        # 回傳所有合格樣本的詳細檢查紀錄串列。
        return records

    # 定義依指定比例與回合數進行多回合隨機資料集拆分的方法。
    def split(self, records, ratio, runs, stop_event, seed=None):
        # 方法文件字串說明拆分比例限制、回合限制與多回合不重複條件。
        """C：拆分 records 的索引，不搬動或複製圖片與標註。

        ratio：僅支援 (7, 1, 2) 或 (8, 1, 1)。
        runs：獨立拆分回合數，範圍為 1～5。
        seed：選填的隨機種子；不指定時，採用隨機起始值。

        回傳 plans 清單；每回合包含 run、seed、parts、phase。
        parts 的 train／val／test 都是 records 的索引清單。
        各組成員不可與前一回合或其他既有回合完全相同，
        且訓練集必須包含所有類別。這是重複隨機拆分，不是 K-fold。
        """
        # 設定偵錯提示字串說明正在驗證拆分參數並計算各子集樣本數量。
        step_hint = "C1：確認比例與回合數，算出三組數量；看 n、a、b。"
        # 檢查拆分比例是否為允許的組合且執行回合數是否介於 1 到 5 之間。
        if tuple(ratio) not in ((7, 1, 2), (8, 1, 1)) or not 1 <= runs <= 5:
            raise ValueError("不支援的拆分設定")
        # 取得總樣本數量。
        n = len(records)
        # 依比例計算訓練集與驗證集的樣本張數。
        a, b = n * ratio[0] // 10, n * ratio[1] // 10
        # 確保訓練集、驗證集與測試集的樣本數量皆大於零。
        if min(a, b, n - a - b) <= 0:
            raise ValueError("資料量不足，拆分會產生空集合")
        # 根據是否傳入固定種子建立主隨機數產生器實例。
        randomizer = random.Random(seed if seed is not None else random.SystemRandom().getrandbits(64))
        # 初始化存放所有回合拆分計畫的串列。
        plans = []
        # 依序為每一個訓練回合產生獨立且合格的資料拆分。
        for run in range(1, runs + 1):
            # 最多嘗試 2000 次隨機打亂以尋找符合所有限制條件的拆分結果。
            for _ in range(2000):
                # 檢查使用者是否已觸發取消工作事件。
                check_cancel(stop_event)
                # 設定偵錯提示字串說明正在產生本回合隨機種子並打亂索引。
                step_hint = "C2：產生本次候選拆分的種子，打亂圖片索引；看 run_seed、indexes。"
                # 從主隨機數產生器抽取本回合專用的隨機種子。
                run_seed = randomizer.randrange(2**31)
                # 建立從 0 到 n-1 的樣本索引串列。
                indexes = list(range(n))
                # 使用本回合種子建立獨立隨機產生器並原地打亂索引順序。
                random.Random(run_seed).shuffle(indexes)
                # 設定偵錯提示字串說明正在將打亂後的索引切分為三個排序子集。
                step_hint = "C3：依數量切成 train/val/test；parts 裡是索引，還沒寫入檔案。"
                # 依計算出的數量切分訓練、驗證與測試集索引並各自排序。
                parts = {"train": sorted(indexes[:a]), "val": sorted(indexes[a:a+b]),
                         "test": sorted(indexes[a+b:])}
                # 設定偵錯提示字串說明正在檢查子集唯一性與訓練集類別涵蓋率。
                step_hint = "C4：三個子集都不能與先前回合完全相同，且 train 必須包含所有類別。"
                # 若任一子集成員與先前回合完全相同則捨棄並重新嘗試。
                if any(any(parts[k] == previous["parts"][k] for k in parts) for previous in plans):
                    continue
                # 若訓練集中有任何一個類別的標註物件總數為零則捨棄並重新嘗試。
                if any(sum(records[i]["counts"][c] for i in parts["train"]) == 0
                       for c in range(len(records[0]["counts"]))):
                    continue
                # 設定偵錯提示字串說明已找到合格拆分並加入計畫清單。
                step_hint = "C5：此拆分合格，加入 plans；break 表示這一回合已選好。"
                # 將本回合編號、種子、拆分索引與初始狀態加入計畫串列。
                plans.append({"run": run, "seed": run_seed, "parts": parts, "phase": "pending"})
                # 成功找到合格拆分後跳出嘗試迴圈並進入下一回合。
                break
            # 若嘗試 2000 次仍無法找到合格拆分則拋出數值錯誤。
            else:
                raise ValueError("無法找到各回合不同且 Train 包含所有類別的拆分；請增加資料或減少回合")
        # 設定偵錯提示字串說明所有回合的資料拆分皆已完成。
        step_hint = "C6：所有回合拆分完成；回傳 plans，原始檔案沒有移動。"
        # 回傳包含所有回合拆分計畫的串列。
        return plans

    # 定義將各回合影像路徑清單與 YOLO 設定檔寫入專案目錄的方法。
    def write_lists(self, project, records, plans, names):
        # 方法文件字串說明輸出檔案結構及原地更新 plans 的行為。
        """D：寫出各回合的圖片路徑清單與 YOLO 資料設定檔。

        project：由管理器建立的實驗專案資料夾。
        records、plans：分別由 inspect()、split() 回傳。
        names：依類別編號排列的名稱清單。

        每個 run_XX 資料夾產生 train.txt、val.txt、test.txt、data.yaml。
        清單內容是原始圖片的絕對路徑，不是框選標註。
        原地更新 plans 中的 data_yaml 與 artifacts，回傳值為 None。
        """
        # 取得實驗專案根目錄的絕對正規化路徑物件。
        project = Path(project).resolve()
        # 依序處理每一個訓練回合的拆分計畫。
        for plan in plans:
            # 設定偵錯提示字串說明正在準備本回合輸出資料夾與設定字典。
            step_hint = "D1：準備這回合的輸出位置、YAML 設定及指紋表；看 folder、spec。"
            # 組合目前回合專屬的輸出子資料夾路徑。
            folder = Path(project) / f"run_{plan['run']:02d}"
            # 初始化 YOLO 資料集 YAML 設定字典並填入根路徑與類別名稱。
            spec = {"path": str(folder), "names": names}
            # 初始化記錄本回合所有輸出檔案雜湊指紋的字典。
            artifacts = {}
            # 依序走訪訓練、驗證與測試三個子集及其對應圖片索引。
            for split, indexes in plan["parts"].items():
                # 設定偵錯提示字串說明正在寫入單一子集的圖片路徑清單檔。
                step_hint = "D2：把這個子集的圖片絕對路徑寫成清單；看 split、indexes、path。"
                # 組合該子集清單文字檔的完整輸出路徑。
                path = folder / f"{split}.txt"
                # 將對應索引的圖片路徑組成換行分隔字串並原子化寫入檔案。
                atomic_write(path, ("\n".join(records[i]["image"] for i in indexes) + "\n").encode("utf-8"))
                # 在 YAML 設定字典中記錄該子集清單檔的完整路徑。
                spec[split] = str(path)
                # 計算剛寫入清單檔的 SHA-256 指紋並存入產物字典。
                artifacts[str(path)] = digest(path)
            # 設定偵錯提示字串說明正在生成並寫入本回合的 data.yaml 設定檔。
            step_hint = "D3：寫入本回合 data.yaml，讓 YOLO 找到三份清單與類別名稱。"
            # 組合本回合 data.yaml 設定檔的完整輸出路徑。
            data_yaml = folder / "data.yaml"
            # 將設定字典序列化為保留原始順序與 Unicode 字元的 YAML 並原子化寫入。
            atomic_write(data_yaml, yaml.safe_dump(spec, allow_unicode=True, sort_keys=False).encode("utf-8"))
            # 計算 data.yaml 的 SHA-256 指紋並存入產物字典。
            artifacts[str(data_yaml)] = digest(data_yaml)
            # 設定偵錯提示字串說明正在將設定檔路徑與指紋更新回原計畫字典。
            step_hint = "D4：把 YAML 路徑和檔案指紋存回 plan；此方法直接更新原 plans。"
            # 原地更新目前回合計畫字典中的 YAML 路徑與產物指紋記錄。
            plan.update(data_yaml=str(data_yaml), artifacts=artifacts)

    # 定義比對所有相關檔案雜湊指紋以驗證資料快照一致性的函式。
    def verify_snapshot(self, manifest, stop_event):
        # 方法文件字串說明驗證範圍與發現檔案遭竄改時的例外處理方式。
        """E：檢查實驗紀錄中的檔案是否仍與準備資料時相同。

        manifest：管理器保存的實驗紀錄，須包含 class_source、records、plans。
        依序檢查類別來源檔、原始圖片與標註、各回合清單與 YAML。
        全部一致時正常結束並回傳 None；不一致時拋出例外。
        此方法只驗證資料快照，不負責檢查模型權重。
        """
        # 設定偵錯提示字串說明正在比對類別來源檔案的雜湊指紋。
        step_hint = "E1：比對類別來源檔指紋；來源可能是 YAML 或類別文字檔。"
        # 重新計算類別來源檔指紋並比對是否與實驗紀錄中保存的一致。
        if digest(manifest["class_source"]["path"]) != manifest["class_source"]["sha256"]:
            raise ValueError("類別來源檔已變更，拒絕沿用原訓練")
        # 設定偵錯提示字串說明正在逐筆比對原始圖片與標註檔案指紋。
        step_hint = "E2：逐一比對每張圖片及其標註的指紋；看 record、key。"
        # 依序走訪實驗紀錄中的每一筆樣本紀錄。
        for record in manifest["records"]:
            # 檢查使用者是否已觸發取消工作事件。
            check_cancel(stop_event)
            # 分別驗證該樣本的圖片檔與標註檔雜湊指紋。
            for key in ("image", "label"):
                # 若重新計算的指紋與紀錄中的指紋不符則拋出資料變更錯誤。
                if digest(record[key]) != record[key + "_sha256"]:
                    raise ValueError(f"資料已變更，拒絕沿用原訓練：{record[key]}")
        # 設定偵錯提示字串說明正在比對各回合產生的清單與 YAML 檔指紋。
        step_hint = "E3：比對拆分清單與產生的 YAML；全部相同就正常返回。"
        # 依序走訪實驗紀錄中的每一個訓練回合計畫。
        for plan in manifest["plans"]:
            # 依序檢查該回合所有輸出產物檔案的雜湊指紋。
            for path, sha in plan["artifacts"].items():
                # 若輸出檔案指紋與紀錄不符則拋出清單或設定已變更錯誤。
                if digest(path) != sha:
                    raise ValueError(f"拆分清單或 YAML 已變更：{path}")