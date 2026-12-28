# 匯入 OpenCV 函式庫用於影像讀取、灰階轉換與梯度計算。
import cv2
# 匯入 NumPy 函式庫用於數值陣列與統計指標運算。
import numpy as np
# 匯入 Pandas 函式庫用於建立資料表與輸出 CSV 報表。
import pandas as pd
# 從 pathlib 模組匯入 Path 類別用於處理檔案與目錄路徑。
from pathlib import Path


# 定義計算與統計各類瑕疵影像 Sobel 梯度分布的模型類別。
class GradientAnalysisModel:
    # 類別文件字串說明此模型專責於梯度分析而不處理介面或顯示邏輯。
    """
    Model：
    負責 Sobel Gradient Magnitude 分析。
    不處理 UI。
    不處理按鈕事件。
    不處理畫面顯示。
    """

    # 定義初始化方法並設定輸入來源目錄、輸出目錄與邊緣判定門檻。
    def __init__(
        self,
        # 設定預設的輸入影像資料夾路徑。
        input_dir="D:\\all_data_yolo_RGB_seg\\det_rgb\\valid\\images",
        # 設定輸出分析結果的目錄路徑預設為 None。
        output_dir=None,
        # 設定判定強邊緣像素的梯度強度門檻值預設為 30。
        edge_threshold=30
    ):
        # 將輸入資料夾路徑字串轉換為 Path 物件。
        self.input_dir = Path(input_dir)

        # 若未指定輸出路徑則在輸入目錄下建立預設結果資料夾。
        if output_dir is None:
            # 組合預設的梯度分析結果資料夾路徑。
            self.output_dir = self.input_dir / "gradient_analysis_result"
        # 若有指定輸出路徑則將其轉換為 Path 物件。
        else:
            # 儲存使用者指定的輸出資料夾路徑。
            self.output_dir = Path(output_dir)

        # 儲存用於計算邊緣密度的梯度強度門檻值。
        self.edge_threshold = edge_threshold

        # 定義支援讀取的影像檔案副檔名清單。
        self.image_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

        # 建立輸出結果資料夾若目錄已存在則忽略。
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # 定義執行完整梯度分析流程並匯出逐張與彙整報表的方法。
    def run_analysis(self):
        # 取得輸入目錄內所有符合支援格式的影像路徑清單。
        image_paths = self.get_image_paths()

        # 若資料夾中找不到任何有效影像檔案則拋出找不到檔案錯誤。
        if len(image_paths) == 0:
            raise FileNotFoundError(f"找不到影像：{self.input_dir}")

        # 初始化存放所有影像分析數據字典的串列。
        results = []

        # 依序走訪每一張影像路徑進行梯度計算與統計。
        for image_path in image_paths:
            # 呼叫單張影像分析方法取得統計字典與梯度矩陣。
            output = self.analyze_single_image(image_path)

            # 若影像無法正常讀取導致回傳空值則略過不處理。
            if output is None:
                continue

            # 解包取得單張統計結果字典與二維梯度強度陣列。
            result, gradient = output
            # 將本張影像的統計結果加入總結果串列中。
            results.append(result)

            # 將計算出的梯度強度矩陣轉換並儲存為灰階圖檔。
            self.save_gradient_image(
                # 傳入二維梯度強度陣列。
                gradient=gradient,
                # 傳入原始影像路徑以沿用主檔名命名。
                image_path=image_path
            )

        # 將所有影像的統計結果串列轉換為 Pandas 資料表。
        df = pd.DataFrame(results)

        # 組合逐張影像梯度分析結果 CSV 檔案的完整路徑。
        result_csv = self.output_dir / "gradient_analysis_result.csv"
        # 將逐張影像分析資料表以 UTF-8 BOM 編碼匯出為 CSV 檔案。
        df.to_csv(result_csv, index=False, encoding="utf-8-sig")

        # 依據瑕疵類別分組計算各項梯度指標的彙整統計表。
        summary_df = self.generate_summary(df)

        # 組合各類別彙整統計 CSV 檔案的完整路徑。
        summary_csv = self.output_dir / "gradient_analysis_summary.csv"
        # 將各類別彙整統計表以 UTF-8 BOM 編碼匯出為 CSV 檔案。
        summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

        # 回傳包含兩份資料表與所有輸出路徑的結果字典。
        return {
            # 存入逐張影像分析的 DataFrame 物件。
            "dataframe": df,
            # 存入按類別彙整的 DataFrame 物件。
            "summary_dataframe": summary_df,
            # 存入逐張結果 CSV 檔案路徑。
            "result_csv": result_csv,
            # 存入彙整結果 CSV 檔案路徑。
            "summary_csv": summary_csv,
            # 存入梯度灰階圖的存放資料夾路徑。
            "gradient_image_dir": self.output_dir / "gradient_images"
        }

    # 定義搜尋輸入資料夾內所有支援格式影像檔案路徑的方法。
    def get_image_paths(self):
        # 初始化存放符合格式影像路徑的串列。
        image_paths = []

        # 依序走訪支援的副檔名並收集對應的檔案路徑。
        for ext in self.image_exts:
            # 使用 glob 匹配該副檔名的檔案並加入路徑串列。
            image_paths.extend(self.input_dir.glob(f"*{ext}"))

        # 回傳依檔名順序排列的影像路徑串列。
        return sorted(image_paths)

    # 定義讀取單張影像並計算其 Sobel 梯度與各項統計指標的方法。
    def analyze_single_image(self, image_path):
        # 使用 OpenCV 讀取指定路徑的彩色影像陣列。
        image = cv2.imread(str(image_path))

        # 若影像讀取失敗或檔案損毀則回傳 None。
        if image is None:
            return None

        # 根據影像檔案名稱解析對應的瑕疵類別名稱。
        defect_class = self.parse_defect_class(image_path.name)

        # 將 BGR 彩色影像轉換為單通道灰階影像。
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 計算灰階影像的二維 Sobel 梯度強度矩陣。
        gradient = self.compute_sobel_gradient(gray)

        # 將二維梯度矩陣攤平為一維陣列以加速統計運算。
        values = gradient.ravel()

        # 建立並整理該張影像所有梯度統計指標的字典。
        result = {
            # 記錄原始影像的檔案名稱。
            "filename": image_path.name,
            # 記錄解析出的瑕疵類別名稱。
            "class": defect_class,
            # 記錄影像的總像素數量。
            "pixel_count": int(values.size),
            # 計算所有像素梯度強度的算術平均值。
            "gradient_mean": float(np.mean(values)),
            # 計算所有像素梯度強度的標準差。
            "gradient_std": float(np.std(values)),
            # 計算所有像素梯度強度的中位數。
            "gradient_median": float(np.median(values)),
            # 取得所有像素中的最小梯度強度值。
            "gradient_min": float(np.min(values)),
            # 取得所有像素中的最大梯度強度值。
            "gradient_max": float(np.max(values)),
            # 計算梯度強度的第 90 百分位數。
            "gradient_p90": float(np.percentile(values, 90)),
            # 計算梯度強度的第 95 百分位數。
            "gradient_p95": float(np.percentile(values, 95)),
            # 計算梯度強度的第 99 百分位數。
            "gradient_p99": float(np.percentile(values, 99)),
            # 記錄本次使用的邊緣判定門檻值。
            "edge_threshold": self.edge_threshold,
            # 計算梯度強度超過門檻值的像素所佔比例。
            "edge_density": float(np.mean(values > self.edge_threshold))
        }

        # 回傳單張影像統計字典與二維梯度強度陣列。
        return result, gradient

    # 定義依據檔案名稱關鍵字判斷瑕疵類別的方法。
    def parse_defect_class(self, filename):
        # 將檔案名稱轉換為全小寫字串以便進行關鍵字比對。
        name = filename.lower()

        # 若檔名包含 bubble 關鍵字則回傳氣泡類別。
        if "bubble" in name:
            return "bubble"
        # 若檔名包含 dust 關鍵字則回傳灰塵類別。
        elif "dust" in name:
            return "dust"
        # 若檔名包含 scratch 關鍵字則回傳刮痕類別。
        elif "scratch" in name:
            return "scratch"
        # 若檔名包含 specks 關鍵字則回傳斑點類別。
        elif "specks" in name:
            return "specks"
        # 若皆不包含已知關鍵字則回傳未知類別。
        else:
            return "unknown"

    # 定義計算灰階影像水平與垂直 Sobel 梯度並合併強度的函式。
    def compute_sobel_gradient(self, gray):
        # 將灰階影像轉換為 32 位元浮點數格式以避免計算溢位。
        gray_float = gray.astype(np.float32)

        # 使用 3x3 Sobel 運算子計算水平方向的像素強度一階導數。
        gx = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
        # 使用 3x3 Sobel 運算子計算垂直方向的像素強度一階導數。
        gy = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)

        # 計算水平與垂直梯度的歐幾里得範數作為總梯度強度。
        gradient = cv2.magnitude(gx, gy)

        # 回傳計算完成的二維梯度強度矩陣。
        return gradient

    # 定義將梯度強度矩陣正規化為 8 位元灰階圖並存檔的方法。
    def save_gradient_image(self, gradient, image_path):
        # 取得不含副檔名的原始影像主檔名。
        base_name = image_path.stem

        # 將梯度矩陣線性正規化至 0 到 255 區間並轉為無號整數格式。
        gradient_norm = cv2.normalize(
            # 傳入原始梯度強度陣列。
            gradient,
            # 設定輸出陣列參數為 None 以建立新陣列。
            None,
            # 設定正規化後的最小值為 0。
            0,
            # 設定正規化後的最大值為 255。
            255,
            # 指定採用最小最大線性縮放正規化模式。
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        # 組合梯度灰階圖的輸出子資料夾路徑。
        gradient_dir = self.output_dir / "gradient_images"
        # 確保梯度灰階圖輸出資料夾存在若已存在則略過。
        gradient_dir.mkdir(parents=True, exist_ok=True)

        # 組合梯度圖檔的完整儲存路徑與檔名。
        save_path = gradient_dir / f"{base_name}_gradient.png"

        # 使用 OpenCV 將正規化後的梯度灰階影像寫入磁碟。
        cv2.imwrite(str(save_path), gradient_norm)

    # 定義依照瑕疵類別分組並計算各項梯度指標平均值與標準差的方法。
    def generate_summary(self, df):
        # 若輸入的統計資料表為空則直接回傳空的 DataFrame。
        if df.empty:
            return pd.DataFrame()

        # 依照瑕疵類別欄位分組並彙整影像張數與各項梯度統計指標。
        summary_df = df.groupby("class").agg(
            # 計算每個類別包含的影像總張數。
            image_count=("filename", "count"),
            # 計算各類別平均梯度的平均值。
            gradient_mean_avg=("gradient_mean", "mean"),
            # 計算各類別平均梯度的標準差。
            gradient_mean_std=("gradient_mean", "std"),
            # 計算各類別梯度標準差的平均值。
            gradient_std_avg=("gradient_std", "mean"),
            # 計算各類別梯度標準差的標準差。
            gradient_std_std=("gradient_std", "std"),
            # 計算各類別第 95 百分位梯度的平均值。
            gradient_p95_avg=("gradient_p95", "mean"),
            # 計算各類別第 95 百分位梯度的標準差。
            gradient_p95_std=("gradient_p95", "std"),
            # 計算各類別邊緣密度的平均值。
            edge_density_avg=("edge_density", "mean"),
            # 計算各類別邊緣密度的標準差。
            edge_density_std=("edge_density", "std"),
            # 計算各類別最大梯度強度的平均值。
            gradient_max_avg=("gradient_max", "mean")
        ).reset_index()

        # 回傳重設索引後的各類別梯度彙整統計資料表。
        return summary_df