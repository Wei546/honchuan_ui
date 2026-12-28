# 從 pathlib 模組匯入 Path 類別用於處理檔案路徑。
from pathlib import Path

# 從 Model.validation_model 模組匯入標準瑕疵類別名稱元組 NAMES。
from Model.validation_model import NAMES


# 定義支援讀取的圖片副檔名格式元組。
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


# 定義讀取單一標記檔案並解析出類別與邊界框資訊的函式。
def read_labels(path):
    # 初始化存放解析後標註結果的串列。
    annotations = []
    # 讀取標記檔所有文字行並從第一行開始編號走訪。
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        # 將目前文字行依空白字元分割成多個欄位。
        fields = line.split()
        # 若該行為空白行則直接略過不處理。
        if not fields:
            continue
        # 嘗試解析類別編號與邊界框座標並捕捉格式錯誤。
        try:
            # 將第一個欄位轉換為整數類別編號。
            index = int(fields[0])
            # 檢查類別編號是否合法且欄位總數必須為一或五個。
            if not 0 <= index < len(NAMES) or len(fields) not in (1, 5):
                raise ValueError
            # 預設邊界框座標為空值代表整張圖片標註。
            box = None
            # 若欄位總數為五個則進一步解析偵測框座標。
            if len(fields) == 5:
                # 將後方四個欄位轉換為浮點數中心點座標與寬高。
                x, y, w, h = map(float, fields[1:])
                # 檢查正規化中心點與寬高數值是否落在合法範圍內。
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError
                # 將中心點與寬高換算為左上角與右下角正規化座標。
                box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        # 若數值轉換或格式檢查失敗則拋出明確的錯誤提示。
        except ValueError:
            raise ValueError(f"{path.name} 第 {number} 行標記錯誤，請確認類別 0–3 及 YOLO 座標。") from None
        # 將轉換後的瑕疵類別名稱與邊界框座標加入標註串列。
        annotations.append((NAMES[index], box))
    # 若有多筆標註卻包含無邊界框的整圖標記則拋出錯誤。
    if len(annotations) > 1 and any(box is None for _, box in annotations):
        raise ValueError(f"{path.name} 有多筆標記，請為每筆提供偵測框座標。")
    # 回傳解析完成的標註結果串列。
    return annotations


# 定義載入資料夾中所有圖片並配對對應標記檔的函式。
def load_samples(images, labels):
    # 將傳入的圖片資料夾字串或路徑轉換為 Path 物件。
    images = Path(images)
    # 將傳入的標記資料夾字串或路徑轉換為 Path 物件。
    labels = Path(labels)
    # 檢查圖片與標記資料夾是否皆確實存在。
    if not images.is_dir() or not labels.is_dir():
        raise ValueError("請確認 images 和 labels 資料夾都存在。")
    # 初始化存放有效圖片與標註配對的樣本串列。
    samples = []
    # 初始化記錄已使用標記檔路徑的集合以避免重複對應。
    used = set()
    # 遞迴搜尋圖片資料夾下所有檔案並依路徑名稱排序走訪。
    for image in sorted(images.rglob("*")):
        # 若項目不是一般檔案或副檔名不在支援清單中則略過。
        if not image.is_file() or image.suffix.lower() not in IMAGE_TYPES:
            continue
        # 根據圖片相對路徑推算出對應的標記文字檔路徑。
        label = labels / image.relative_to(images).with_suffix(".txt")
        # 若對應的標記檔案不存在則拋出缺少標記檔錯誤。
        if not label.is_file():
            raise ValueError(f"缺少標記檔案：{label}")
        # 若該標記檔案已被其他圖片使用則拋出重複對應錯誤。
        if label in used:
            raise ValueError(f"多張圖片對應同一個標記檔案：{label}")
        # 將目前已配對的標記檔路徑加入已使用集合中。
        used.add(label)
        # 讀取標記檔內容並與圖片路徑組成元組加入樣本串列。
        samples.append((image, read_labels(label)))
    # 若資料夾中沒有任何可驗證的有效圖片則拋出錯誤。
    if not samples:
        raise ValueError("images 資料夾中找不到可驗證的圖片。")
    # 回傳所有圖片路徑與標註資訊配對完成的樣本串列。
    return samples