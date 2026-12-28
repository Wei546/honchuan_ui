# 以專案檔案位置定位本機權重。
from pathlib import Path

# 組員將專案移到其他磁碟時仍沿用同一個相對目錄。
PRETRAINED_DIR = Path(__file__).resolve().parents[1] / "weight" / "pretrained model"

# 依選單順序對應分類模型的顯示名稱與本機檔名。
CLS_WEIGHTS = {
    # 將預設分類選項對應到 YOLO26L。
    "yolo26L-cls": "yolo26l-cls.pt",
    # 將第二個分類選項對應到 YOLO11L。
    "yolo11L-cls": "yolo11l-cls.pt",
}

# 依選單順序對應偵測模型的顯示名稱與本機檔名。
DET_WEIGHTS = {
    # 將預設偵測選項對應到 YOLO26L。
    "yolo26L-det": "yolo26l-det.pt",
    # 將第二個偵測選項對應到 YOLO11L。
    "yolo11L-det": "yolo11l-det.pt",
}


# 驗證目前階段的本機權重並回傳完整路徑。
def pretrained_path(settings, classify):
    # 依訓練階段選擇對應的模型清單。
    options = CLS_WEIGHTS if classify else DET_WEIGHTS
    # 舊專案若未記錄分類模型則沿用 YOLO26L。
    filename = settings.get("cls_model", "yolo26l-cls.pt") if classify else settings["model"]
    # 舊版偵測設定的檔名沒有任務後綴。
    if not classify and filename in ("yolo26l.pt", "yolo11l.pt"):
        # 將舊版檔名轉為本機偵測權重檔名。
        filename = filename.replace(".pt", "-det.pt")
    # 避免載入其他階段或選單以外的模型。
    if filename not in options.values():
        # 指出不符合目前階段的權重檔名。
        raise ValueError(f"不支援的預訓練權重：{filename}")
    # 將選單檔名組合為本機絕對路徑。
    path = PRETRAINED_DIR / filename
    # 在模型載入前攔截不存在或空白的檔案。
    if not path.is_file() or not path.stat().st_size:
        # 顯示缺少的檔案位置以便使用者補齊權重。
        raise FileNotFoundError(f"找不到有效的本機預訓練權重：{path}")
    # 傳回完整路徑供訓練框架直接載入。
    return str(path)
