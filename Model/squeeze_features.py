# 匯入處理檔案路徑的類別。
from pathlib import Path
# 匯入序列化與保存資料庫物件的模組。
import pickle

# 匯入數值陣列運算函式庫。
import numpy as np
# 匯入影像讀取與色彩轉換工具。
from PIL import Image

# 匯入類別名稱、瑕疵區塊資料夾與資料集切分設定。
from Model.three_stage_dataset import CLASSES, ROI, SPLITS
# 匯入原子寫入檔案與檢查取消狀態的工具函式。
from Model.training_dataset_model import atomic_write, check_cancel


# 使用完整瑕疵框建立固定尺寸的 RGB 輸入並套用 ImageNet 正規化。
def roi_transform():
    # 匯入影像前處理與正規化轉換工具。
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    # 依序將影像縮放至固定尺寸、轉為張量並套用 ImageNet 正規化參數。
    return Compose([Resize((224, 224)), ToTensor(),
                    Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


# 逐組萃取特徵並單獨輸出供驗證頁訓練支援向量機的訓練集資料庫。
def extract_features(config, output, stop, publish):
    # 匯入 PyTorch 深度學習框架。
    import torch
    # 匯入 SqueezeNet 1.1 模型與其預訓練權重設定。
    from torchvision.models import squeezenet1_1, SqueezeNet1_1_Weights

    # 取得設定檔中的訓練參數區塊。
    settings = config["training"]
    # 讀取指定的運算裝置設定。
    device = settings["device"]
    # 若未指定裝置則依 CUDA 可用性自動選擇 GPU 或 CPU。
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # 建立瑕疵影像的前處理轉換流程。
    transform = roi_transform()
    # 載入預訓練 SqueezeNet 1.1 的特徵萃取層並設為推論模式後移至目標裝置。
    model = squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1).features.eval().to(device)
    # 組合瑕疵影像資料集的根目錄路徑。
    root = Path(config["dataset"]["dataset_dir"]) / ROI
    # 指定特徵輸出資料夾路徑。
    target = output / "features"
    # 建立特徵輸出資料夾並允許目錄已存在。
    target.mkdir(exist_ok=True)
    # 將每批處理張數限制在設定值與 64 張之間。
    batch = min(settings["batch"], 64)
    # 初始化記錄各資料集樣本數量的字典。
    counts = {}
    # 逐一處理訓練、驗證與測試等各個資料切分組別。
    for group in SPLITS.values():
        # 搜尋並排序目前組別下所有類別子資料夾中的 PNG 影像路徑。
        paths = sorted((root / group).glob("*/*.png"))
        # 初始化存放所有批次特徵向量的清單。
        vectors = []
        # 依照批次大小分段走訪目前組別的所有影像。
        for start in range(0, len(paths), batch):
            # 在處理每個批次前檢查使用者是否觸發取消作業。
            check_cancel(stop)
            # 初始化目前批次轉換後的影像張量清單。
            inputs = []
            # 讀取目前批次內的每張影像並完成前處理轉換。
            for path in paths[start:start + batch]:
                # 開啟影像檔案以確保讀取完成後自動釋放資源。
                with Image.open(path) as image:
                    # 將影像轉為 RGB 格式並套用正規化轉換後加入清單。
                    inputs.append(transform(image.convert("RGB")))
            # 全域平均池化後對每個樣本獨立進行 L2 正規化。
            with torch.inference_mode():
                # 堆疊批次張量並透過模型前向傳播後對空間維度執行全域平均池化。
                pooled = model(torch.stack(inputs).to(device)).mean(dim=(2, 3))
                # 對特徵維度進行 L2 正規化並轉回 CPU 的 NumPy 陣列後存入清單。
                vectors.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
        # 將所有批次的特徵陣列串接成單一特徵矩陣。
        features = np.concatenate(vectors)
        # 依據每張影像的父資料夾名稱轉換為對應的類別索引陣列。
        labels = np.array([CLASSES.index(p.parent.name) for p in paths], dtype=np.int64)
        # 檢查特徵矩陣維度是否為 512 維且每個向量的 L2 範數是否皆為 1。
        if features.shape != (len(paths), 512) or not np.allclose(np.linalg.norm(features, axis=1), 1):
            # 若維度或正規化驗證失敗則拋出數值錯誤並說明異常組別。
            raise ValueError(f"{group} 的特徵維度或正規化結果有誤")
        # 計算所有影像相對於根目錄的 POSIX 格式路徑清單。
        files = [p.relative_to(root).as_posix() for p in paths]
        # 將目前組別的特徵、標籤、檔案路徑與類別名稱儲存為壓縮 NumPy 檔案。
        np.savez(target / f"{group}.npz", X=features, y=labels, files=files, class_names=CLASSES)
        # 若目前處理的是訓練集則額外建立序列化特徵資料庫檔案。
        if group == "Train":
            # 組裝包含特徵矩陣、標籤與模型資訊的訓練集資料庫字典。
            database = dict(features=features, labels=labels, class_names=list(CLASSES), files=files,
                            backbone="squeezenet1_1_imagenet", feature_normalized=True, roi_size=224)
            # 以原子寫入方式將序列化的資料庫儲存為 pickle 檔案。
            atomic_write(target / "defect_feature_database_squeezenet.pkl", pickle.dumps(database))
        # 記錄目前組別已完成特徵萃取的影像數量。
        counts[group] = len(paths)
        # 發送日誌訊息通知介面目前組別的特徵矩陣維度。
        publish({"type": "log", "text": f"{group} 特徵矩陣 {len(paths)} × 512"})
    # 回傳各組別已處理的影像數量字典。
    return counts