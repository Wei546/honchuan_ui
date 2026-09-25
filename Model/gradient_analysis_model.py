# models/gradient_analysis_model.py

import cv2
import numpy as np
import pandas as pd
from pathlib import Path


class GradientAnalysisModel:
    """
    Model：
    負責 Sobel Gradient Magnitude 分析。
    不處理 UI。
    不處理按鈕事件。
    不處理畫面顯示。
    """

    def __init__(
        self,
        input_dir="D:\\all_data_yolo_RGB_seg\\det_rgb\\valid\\images",
        output_dir=None,
        edge_threshold=30
    ):
        self.input_dir = Path(input_dir)

        if output_dir is None:
            self.output_dir = self.input_dir / "gradient_analysis_result"
        else:
            self.output_dir = Path(output_dir)

        self.edge_threshold = edge_threshold

        self.image_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ==================================================
    # 1. 主分析流程
    # ==================================================
    def run_analysis(self):
        image_paths = self.get_image_paths()

        if len(image_paths) == 0:
            raise FileNotFoundError(f"找不到影像：{self.input_dir}")

        results = []

        for image_path in image_paths:
            output = self.analyze_single_image(image_path)

            if output is None:
                continue

            result, gradient = output
            results.append(result)

            self.save_gradient_image(
                gradient=gradient,
                image_path=image_path
            )

        df = pd.DataFrame(results)

        result_csv = self.output_dir / "gradient_analysis_result.csv"
        df.to_csv(result_csv, index=False, encoding="utf-8-sig")

        summary_df = self.generate_summary(df)

        summary_csv = self.output_dir / "gradient_analysis_summary.csv"
        summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

        return {
            "dataframe": df,
            "summary_dataframe": summary_df,
            "result_csv": result_csv,
            "summary_csv": summary_csv,
            "gradient_image_dir": self.output_dir / "gradient_images"
        }

    # ==================================================
    # 2. 取得圖片路徑
    # ==================================================
    def get_image_paths(self):
        image_paths = []

        for ext in self.image_exts:
            image_paths.extend(self.input_dir.glob(f"*{ext}"))

        return sorted(image_paths)

    # ==================================================
    # 3. 單張影像分析
    # ==================================================
    def analyze_single_image(self, image_path):
        image = cv2.imread(str(image_path))

        if image is None:
            return None

        defect_class = self.parse_defect_class(image_path.name)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        gradient = self.compute_sobel_gradient(gray)

        values = gradient.ravel()

        result = {
            "filename": image_path.name,
            "class": defect_class,
            "pixel_count": int(values.size),
            "gradient_mean": float(np.mean(values)),
            "gradient_std": float(np.std(values)),
            "gradient_median": float(np.median(values)),
            "gradient_min": float(np.min(values)),
            "gradient_max": float(np.max(values)),
            "gradient_p90": float(np.percentile(values, 90)),
            "gradient_p95": float(np.percentile(values, 95)),
            "gradient_p99": float(np.percentile(values, 99)),
            "edge_threshold": self.edge_threshold,
            "edge_density": float(np.mean(values > self.edge_threshold))
        }

        return result, gradient

    # ==================================================
    # 4. 解析瑕疵類別
    # ==================================================
    def parse_defect_class(self, filename):
        name = filename.lower()

        if "bubble" in name:
            return "bubble"
        elif "dust" in name:
            return "dust"
        elif "scratch" in name:
            return "scratch"
        elif "specks" in name:
            return "specks"
        else:
            return "unknown"

    # ==================================================
    # 5. Sobel Gradient Magnitude
    # ==================================================
    def compute_sobel_gradient(self, gray):
        gray_float = gray.astype(np.float32)

        gx = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)

        gradient = cv2.magnitude(gx, gy)

        return gradient

    # ==================================================
    # 6. 儲存 Gradient Image
    # ==================================================
    def save_gradient_image(self, gradient, image_path):
        base_name = image_path.stem

        gradient_norm = cv2.normalize(
            gradient,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        gradient_dir = self.output_dir / "gradient_images"
        gradient_dir.mkdir(parents=True, exist_ok=True)

        save_path = gradient_dir / f"{base_name}_gradient.png"

        cv2.imwrite(str(save_path), gradient_norm)

    # ==================================================
    # 7. 類別統計摘要
    # ==================================================
    def generate_summary(self, df):
        if df.empty:
            return pd.DataFrame()

        summary_df = df.groupby("class").agg(
            image_count=("filename", "count"),
            gradient_mean_avg=("gradient_mean", "mean"),
            gradient_mean_std=("gradient_mean", "std"),
            gradient_std_avg=("gradient_std", "mean"),
            gradient_std_std=("gradient_std", "std"),
            gradient_p95_avg=("gradient_p95", "mean"),
            gradient_p95_std=("gradient_p95", "std"),
            edge_density_avg=("edge_density", "mean"),
            edge_density_std=("edge_density", "std"),
            gradient_max_avg=("gradient_max", "mean")
        ).reset_index()

        return summary_df