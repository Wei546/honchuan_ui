# 從 collections 模組匯入 Counter 類別用於計數。
from collections import Counter
# 從 pathlib 模組匯入 Path 類別用於處理檔案路徑。
from pathlib import Path
# 匯入 pickle 模組用於讀取序列化的模型資料。
import pickle

# 匯入 OpenCV 函式庫用於影像處理。
import cv2
# 匯入 NumPy 函式庫用於數值與陣列運算。
import numpy as np


# 取得目前檔案上兩層目錄中的 weight 資料夾路徑。
WEIGHTS = Path(__file__).resolve().parents[1] / "weight"
# 優先使用原本的驗證權重並支援整組存放在訓練模型子目錄。
if not (WEIGHTS / "yolo26l-cls.pt").is_file() and (WEIGHTS / "train model").is_dir():
    WEIGHTS = WEIGHTS / "train model"
# 定義各驗證方法所對應的模型檔案路徑字典。
MODEL_PATHS = {
    # 設定 YOLO 分類模型的權重檔案路徑。
    "yolo26-cls": WEIGHTS / "yolo26l-cls.pt",
    # 設定 YOLO 偵測模型的權重檔案路徑。
    "yolo26-det": WEIGHTS / "yolo26l-det.pt",
    # 設定 SVM 特徵資料庫的檔案路徑。
    "SVM": WEIGHTS / "defect_feature_database_squeezenet.pkl",
}

# 定義所有模型共用的標準瑕疵類別名稱元組。
NAMES = ("bubble", "dust", "scratch", "specks")
# 定義預設的驗證資料來源名稱字串。
SOURCE = "yolo-cls+yolo-det+SVM"
# 定義背景誤檢類別的顯示名稱字串。
EXTRA = "背景"
# 定義漏檢類別的顯示名稱字串。
MISSED = "未偵測"
# 定義要計算的四項評估指標名稱元組。
METRICS = ("Accuracy", "Precision", "Recall", "F1-score")


# 定義根據真實與預測類別配對建立混淆矩陣的函式。
def confusion_matrix(pairs):
    # 統計每一組真實與預測類別配對出現的次數。
    counts = Counter(pairs)
    # 初始化混淆矩陣的預測欄位名稱串列。
    columns = list(NAMES)
    # 初始化混淆矩陣的真實列名稱串列。
    rows = list(NAMES)
    # 逐一檢查所有出現過的真實與預測類別組合。
    for actual, predicted in counts:
        # 若真實類別為背景且尚未加入列名稱則將其新增。
        if actual == EXTRA and EXTRA not in rows:
            rows.append(EXTRA)
        # 若真實或預測類別不在合法範圍內則拋出數值錯誤。
        if actual not in rows or predicted not in (*NAMES, MISSED):
            raise ValueError(f"無法辨識類別：{actual} → {predicted}")
        # 若預測結果為未偵測且尚未加入欄名稱則將其新增。
        if predicted == MISSED and MISSED not in columns:
            columns.append(MISSED)

    # 初始化存放混淆矩陣數值的二維串列。
    matrix = []
    # 依序走訪每一個真實類別列。
    for actual in rows:
        # 初始化目前真實類別的單列數據串列。
        row = []
        # 依序走訪每一個預測類別欄。
        for predicted in columns:
            # 將該真實與預測組合的計數加入目前列中。
            row.append(counts[actual, predicted])
        # 將填寫完成的單列數據加入混淆矩陣中。
        matrix.append(row)
    # 回傳預測欄位名稱串列與混淆矩陣二維串列。
    return columns, matrix


# 定義安全計算除法比值並避免除以零錯誤的函式。
def ratio(numerator, denominator):
    # 若分母為零則直接回傳浮點數零。
    if denominator == 0:
        return 0.0
    # 計算並回傳分子除以分母的商。
    return numerator / denominator


# 定義從混淆矩陣計算各類別指標與宏平均的函式。
def calculate_metrics(matrix):
    # 計算混淆矩陣中所有樣本數量的總和。
    total = sum(map(sum, matrix))
    # 初始化存放各類別評估指標結果的串列。
    scores = []
    # 依序走訪前四個瑕疵類別對應的矩陣列。
    for index, row in enumerate(matrix[:len(NAMES)]):
        # 取得目前類別預測正確的真陽性數量。
        tp = row[index]
        # 計算其他類別被誤判為目前類別的偽陽性數量。
        fp = sum(values[index] for values in matrix) - tp
        # 計算目前類別被漏判或誤判為其他類別的偽陰性數量。
        fn = sum(row) - tp
        # 計算非目前類別且未被誤判為目前類別的真陰性數量。
        tn = total - tp - fp - fn
        # 計算目前類別的準確率。
        accuracy = ratio(tp + tn, total)
        # 計算目前類別的精確率。
        precision = ratio(tp, tp + fp)
        # 計算目前類別的召回率。
        recall = ratio(tp, tp + fn)
        # 計算目前類別的 F1 分數。
        f1 = ratio(2 * tp, 2 * tp + fp + fn)
        # 將目前類別的四項指標組成元組並加入結果串列。
        scores.append((accuracy, precision, recall, f1))

    # 初始化存放四項指標宏平均數值的串列。
    average = []
    # 逐欄將四個瑕疵類別的相同指標打包在一起。
    for column in zip(*scores):
        # 計算該項指標在四個類別上的算術平均值。
        average.append(sum(column) / len(NAMES))
    # 將宏平均指標元組附加到分數串列的最後一筆。
    scores.append(tuple(average))
    # 回傳包含各類別與宏平均指標的完整串列。
    return scores


# 定義結合 SqueezeNet 特徵擷取與 SVM 分類的模型類別。
class SVMClassifier:
    # 定義載入特徵資料庫並訓練 SVM 分類器的初始化方法。
    def __init__(self, path):
        # 從 scikit-learn 匯入支援向量機分類器類別。
        from sklearn.svm import SVC
        # 從 torchvision 匯入 SqueezeNet 1.1 模型與預訓練權重。
        from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1

        # 以二進位讀取模式開啟特徵資料庫檔案。
        with path.open("rb") as file:
            # 反序列化並載入特徵資料庫字典。
            database = pickle.load(file)
        # 取得資料庫中的特徵矩陣。
        features = database["features"]
        # 取得資料庫中的類別標籤陣列。
        labels = database["labels"]
        # 儲存類別編號對應名稱的對照表。
        self.names = database["class_names"]
        # 檢查骨幹網路名稱、正規化狀態與特徵維度是否符合規定。
        if (database["backbone"] != "squeezenet1_1_imagenet"
                or not database["feature_normalized"]
                or features.shape != (len(labels), 512)):
            # 若特徵資料庫格式不符則拋出數值錯誤。
            raise ValueError("特徵資料庫須使用 SqueezeNet 1.1 的 512 維正規化特徵")
        # 檢查資料庫中的所有類別名稱是否與標準名稱完全一致。
        if {self.names[key] for key in np.unique(labels)} != set(NAMES):
            # 若瑕疵類別集合不符則拋出數值錯誤。
            raise ValueError("SVM 特徵資料庫的瑕疵類別不符")

        # 建立使用 RBF 核函數的支援向量機分類器實例。
        self.svm = SVC(kernel="rbf", C=1.0, gamma="scale")
        # 使用載入的特徵與標籤訓練 SVM 模型。
        self.svm.fit(features, labels)

        # 取得 SqueezeNet 1.1 在 ImageNet 上的預訓練權重。
        weights = SqueezeNet1_1_Weights.IMAGENET1K_V1
        # 取得對應預訓練權重的影像前處理轉換流程。
        from Model.squeeze_features import roi_transform
        # 新資料庫保留完整瑕疵框並維持舊資料庫的預處理方式。
        self.transform = roi_transform() if database.get("roi_size") == 224 else weights.transforms()
        # 載入預訓練模型並保留卷積特徵提取層且設為評估模式。
        self.extractor = squeezenet1_1(weights=weights).features.eval()

    # 定義輸入單張影像並回傳預測瑕疵類別名稱的呼叫方法。
    def __call__(self, image):
        # 匯入 PyTorch 函式庫用於張量運算。
        import torch
        # 從 Pillow 匯入 Image 模組用於影像格式轉換。
        from PIL import Image

        # 將 OpenCV 的 BGR 色彩空間影像轉換為 RGB 色彩空間。
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # 將影像套用前處理轉換並在最前面增加批次維度。
        inputs = self.transform(Image.fromarray(rgb)).unsqueeze(0)
        # 關閉梯度計算以加速推論過程。
        with torch.inference_mode():
            # 擷取卷積特徵圖並對空間維度取全局平均池化。
            features = self.extractor(inputs).mean(dim=(2, 3))
            # 對特徵向量進行 L2 正規化。
            features = torch.nn.functional.normalize(features, dim=1)
        # 將特徵張量轉為 NumPy 陣列並交由 SVM 預測類別編號。
        index = self.svm.predict(features.numpy())[0]
        # 根據預測的類別編號回傳對應的瑕疵名稱。
        return self.names[index]


# 定義計算兩個矩形框交集與聯集面積比值的函式。
def intersection_over_union(a, b):
    # 計算兩個矩形在水平方向上的重疊寬度。
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    # 計算兩個矩形在垂直方向上的重疊高度。
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    # 計算兩個矩形重疊區域的交集面積。
    overlap = width * height
    # 計算第一個矩形的總面積。
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    # 計算第二個矩形的總面積。
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    # 回傳交集面積除以聯集面積的 IoU 比值。
    return ratio(overlap, area_a + area_b - overlap)


# 定義將模型偵測框與真實標註框進行一對一配對的函式。
def match_detections(annotations, detections):
    # 檢查標註資料是否僅包含整張圖片的類別而無邊界框座標。
    if annotations and annotations[0][1] is None:
        # 若有偵測結果則取最高信心度的類別否則記為未偵測。
        predicted = detections[0][0] if detections else MISSED
        # 回傳整張圖片的真實類別與預測類別配對。
        return [(annotations[0][0], predicted)]

    # 建立尚未被配對的真實標註框索引集合。
    remaining = set(range(len(annotations)))
    # 初始化所有真實標註框的預設預測結果為未偵測。
    predictions = [MISSED] * len(annotations)
    # 初始化存放多餘誤檢框配對的串列。
    extras = []
    # 依序走訪已按信心度降序排列的每個偵測框。
    for name, box in detections:
        # 初始化目前偵測框的最佳匹配真實框索引。
        best = None
        # 初始化目前找到的最大交併比數值。
        highest = 0.0
        # 依序檢查所有尚未配對的真實標註框。
        for index in sorted(remaining):
            # 計算目前真實標註框與偵測框的交併比。
            overlap = intersection_over_union(annotations[index][1], box)
            # 若交併比大於目前最高紀錄則更新最佳匹配目標。
            if overlap > highest:
                best = index
                highest = overlap
        # 若最高交併比達到 0.5 門檻則視為成功配對。
        if highest >= 0.5:
            # 將該真實標註框的預測結果記錄為偵測框類別。
            predictions[best] = name
            # 從待配對集合中移除已配對的真實標註框索引。
            remaining.remove(best)
        # 若最高交併比未達門檻則視為背景誤檢。
        else:
            # 將背景與誤檢類別的配對加入額外偵測串列。
            extras.append((EXTRA, name))
    # 組合所有真實標註框的原始類別與對應預測結果。
    pairs = [(item[0], predictions[i]) for i, item in enumerate(annotations)]
    # 回傳真實標註配對加上背景誤檢配對的完整串列。
    return pairs + extras


# 定義統一封裝三種驗證模型推論流程的類別。
class ValidationModel:
    # 定義根據模型來源名稱載入並驗證模型設定的初始化方法。
    def __init__(self, source):
        # 儲存目前使用的模型來源名稱。
        self.source = source
        # 取得對應模型權重或資料庫的檔案路徑。
        path = MODEL_PATHS[source]
        # 檢查模型檔案是否存在於指定路徑。
        if not path.is_file():
            # 若檔案不存在則拋出找不到檔案的數值錯誤。
            raise ValueError(f"找不到模型或特徵檔案：{path}")

        # 若驗證來源為 SVM 則建立自訂的 SVM 分類器實例。
        if source == "SVM":
            self.model = SVMClassifier(path)
        # 若驗證來源為 YOLO 系列則載入 Ultralytics 模型。
        else:
            # 從 ultralytics 匯入 YOLO 模型類別。
            from ultralytics import YOLO

            # 從檔案路徑載入預訓練的 YOLO 模型。
            self.model = YOLO(str(path))
            # 根據來源名稱決定預期的模型任務類型。
            task = "classify" if source == "yolo26-cls" else "detect"
            # 檢查模型的任務類型與類別集合是否符合預期設定。
            if self.model.task != task or set(self.model.names.values()) != set(NAMES):
                # 若任務類型或類別名稱不符則拋出數值錯誤。
                raise ValueError(f"{source} 的任務或瑕疵類別不符")

    # 定義對單張圖片執行偵測或裁切分類並回傳配對結果的呼叫方法。
    def __call__(self, path, annotations):
        # 讀取圖片檔案位元組並解碼為彩色影像陣列。
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        # 若圖片解碼失敗則拋出無法讀取圖片的數值錯誤。
        if image is None:
            raise ValueError("無法讀取圖片")

        # 若目前模型為物件偵測模型則執行整張圖片的目標偵測。
        if self.source == "yolo26-det":
            # 執行模型推論並取得第一張圖片的預測結果。
            result = self.model.predict(image, verbose=False)[0]
            # 將偵測框張量搬移至 CPU 並轉換為 NumPy 陣列。
            boxes = result.boxes.cpu().numpy()
            # 初始化存放偵測類別與正規化座標的串列。
            detections = []
            # 依照偵測信心度由高到低排序並走訪索引。
            for index in np.argsort(-boxes.conf):
                # 取得該偵測框預測的類別名稱。
                name = result.names[int(boxes.cls[index])]
                # 將類別名稱與正規化邊界框座標加入偵測串列。
                detections.append((name, boxes.xyxyn[index]))
            # 呼叫配對函式計算真實標註與偵測結果的配對並回傳。
            return match_detections(annotations, detections)

        # 取得讀取影像的高度與寬度像素尺寸。
        height, width = image.shape[:2]
        # 初始化存放各標註框真實與預測類別配對的串列。
        pairs = []
        # 依序走訪圖片中的每一筆真實標註類別與邊界框。
        for actual, box in annotations:
            # 預設待分類影像為整張原始圖片。
            crop = image
            # 若標註中包含邊界框座標則裁切出局部瑕疵區域。
            if box is not None:
                # 解包正規化的左上角與右下角邊界框座標。
                x1, y1, x2, y2 = box
                # 計算裁切區域的左邊界像素座標並限制不小於零。
                left = max(0, int(x1 * width))
                # 計算裁切區域的上邊界像素座標並限制不小於零。
                top = max(0, int(y1 * height))
                # 根據計算出的像素邊界從原圖裁切出目標區域。
                crop = image[top:int(np.ceil(y2 * height)), left:int(np.ceil(x2 * width))]
            # 若使用 SVM 模型則直接呼叫分類器預測裁切影像類別。
            if self.source == "SVM":
                predicted = self.model(crop)
            # 若使用 YOLO 分類模型則執行推論並取得最高機率類別。
            else:
                # 對裁切後的影像執行 YOLO 分類預測。
                result = self.model.predict(crop, verbose=False)[0]
                # 取得預測機率最高的類別名稱。
                predicted = result.names[result.probs.top1]
            # 將真實類別與模型預測類別組成元組加入配對串列。
            pairs.append((actual, predicted))
        # 回傳整張圖片所有標註的真實與預測類別配對串列。
        return pairs