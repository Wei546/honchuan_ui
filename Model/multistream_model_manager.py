# 引入 pathlib 用於處理檔案路徑
from pathlib import Path
# 引入 csv 用於讀寫 CSV 檔案
import csv
# 引入 time 用於計算程式執行時間
import time

# 引入 numpy 進行數值陣列運算
import numpy as np
# 引入 PyTorch 核心庫
import torch
# 引入 PIL 處理影像
from PIL import Image

# 引入自定義的第一流模型 (RGB + VGG16)
from Model.rgb_vgg16_model import RGBVGG16Model
# 引入自定義的第二流模型 (RGB + GoogLeNet)
from Model.rgb_googlenet_model import RGBGoogLeNetModel
# 引入自定義的第三流模型 (Gradient + VGG16)
from Model.gradient_vgg16_model import GradientVGG16Model
# 引入自定義的特徵融合模型與融合方法列舉
from Model.feature_fusion_model import (
    FeatureFusionModel,
    FusionMethod,
)

# 定義多流特徵模型管理員類別
class MultiStreamModelManager:
    # 多流特徵模型管理器。
    # 第一流：RGB Image -> VGG16 conv5_3
    # 第二流：RGB Image -> GoogLeNet Inception 4c
    # 第三流：Gradient Image -> VGG16 conv5_3
    # 第三流與第一流使用完全相同的 VGG16 架構。

    # 定義支援的影像副檔名集合
    IMAGE_EXTENSIONS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff",
    }

    # 類別初始化方法，設定執行裝置
    def __init__(self, device=None):
        # 若未指定 device，則自動偵測是否有 CUDA 可用，否則使用 CPU
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # 初始化第一流模型變數為 None
        self.first_stream_model = None
        # 初始化第二流模型變數為 None
        self.second_stream_model = None
        # 初始化第三流模型變數為 None
        self.third_stream_model = None

        # 設定第一流模型狀態為尚未載入
        self.first_stream_status = "not_loaded"
        # 設定第二流模型狀態為尚未載入
        self.second_stream_status = "not_loaded"
        # 設定第三流模型狀態為尚未載入
        self.third_stream_status = "not_loaded"

        # 實例化特徵融合模型，預設使用五層 db1 小波融合
        self.feature_fusion_model = FeatureFusionModel(
            method=FusionMethod.WAVELET,
            wavelet="db1",
            wavelet_level=5,
        )

    # ==================================================
    # 模型載入區塊
    # ==================================================
    # 定義載入第一流模型的方法
    def load_first_stream(self):
        # 如果第一流模型尚未載入
        if self.first_stream_model is None:
            # 實例化 RGBVGG16 模型並移動到指定裝置
            self.first_stream_model = RGBVGG16Model(
                pretrained=False,
                freeze_backbone=False,
            ).to(self.device)

            # 將第一流模型設為推論 (評估) 模式
            self.first_stream_model.eval()
            # 更新第一流模型狀態為已載入
            self.first_stream_status = "loaded"

        # 回傳第一流模型
        return self.first_stream_model

    # 定義載入第二流模型的方法
    def load_second_stream(self):
        # 如果第二流模型尚未載入
        if self.second_stream_model is None:
            # 實例化 RGBGoogLeNet 模型並移動到指定裝置
            self.second_stream_model = RGBGoogLeNetModel(
                freeze_backbone=False,
            ).to(self.device)

            # 將第二流模型設為推論 (評估) 模式
            self.second_stream_model.eval()
            # 更新第二流模型狀態為已載入
            self.second_stream_status = "loaded"

        # 回傳第二流模型
        return self.second_stream_model

    # 定義載入第三流模型的方法
    def load_third_stream(self):
        # 載入第三流 Gradient + VGG16。
        # 與第一流使用完全相同的網路架構。
        # 如果第三流模型尚未載入
        if self.third_stream_model is None:
            # 實例化 GradientVGG16 模型並移動到指定裝置
            self.third_stream_model = GradientVGG16Model(
                pretrained=False,
                freeze_backbone=False,
            ).to(self.device)

            # 將第三流模型設為推論 (評估) 模式
            self.third_stream_model.eval()
            # 更新第三流模型狀態為已載入
            self.third_stream_status = "loaded"

        # 回傳第三流模型
        return self.third_stream_model

    # ==================================================
    # 圖片前處理區塊
    # ==================================================
    # 定義將圖片讀取為 Tensor 的方法
    def load_image_as_tensor(self, image_path):
        # 將圖片轉成 [1, 3, H, W] Tensor。
        # 不 resize，保留原始 2448x2048 解析度。
        # Gradient 圖片若是單通道灰階圖，convert("RGB") 會將灰階值複製成三個通道。
        
        # 將傳入的路徑字串轉為 Path 物件
        image_path = Path(image_path)

        # 檢查圖片檔案是否存在
        if not image_path.exists():
            # 若不存在則拋出找不到檔案的錯誤
            raise FileNotFoundError(
                f"找不到圖片：{image_path}"
            )

        # 開啟圖片檔案
        with Image.open(image_path) as image:
            # 統一轉換為 RGB 色彩空間
            image = image.convert("RGB")

            # 將圖片轉為 float32 的 NumPy 陣列並正規化到 0~1 之間
            image_np = np.asarray(
                image,
                dtype=np.float32,
            ) / 255.0

        # 定義 ImageNet 預訓練模型使用的平均值
        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32,
        )

        # 定義 ImageNet 預訓練模型使用的標準差
        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32,
        )

        # 執行標準化：(數值 - 平均值) / 標準差
        image_np = (
            image_np - mean
        ) / std

        # 將 NumPy 陣列轉換為 PyTorch Tensor
        tensor = torch.from_numpy(
            image_np
        )

        # 將維度從 [H, W, C] 轉換為 PyTorch 需要的 [C, H, W] 並確保記憶體連續
        tensor = tensor.permute(
            2,
            0,
            1,
        ).contiguous()

        # 在第 0 維增加 Batch 維度，使其變成 [1, C, H, W]
        tensor = tensor.unsqueeze(0)

        # 回傳處理好的 Tensor
        return tensor

    # ==================================================
    # 單張特徵擷取區塊
    # ==================================================
    # 定義擷取第一流特徵的方法
    def extract_first_stream_feature(
        self,
        input_tensor,
    ):
        # 載入第一流模型
        model = self.load_first_stream()
        # 將輸入的 Tensor 移動到模型所在的裝置
        input_tensor = input_tensor.to(
            self.device
        )

        # 關閉梯度計算以節省記憶體與加速推論
        with torch.no_grad():
            # 進行前向傳播提取特徵
            feature = model(input_tensor)

        # 印出第一流提取出的特徵形狀
        print(
            "第一流 conv5_3 shape：",
            tuple(feature.shape),
        )

        # 回傳特徵
        return feature

    # 定義擷取第二流特徵的方法
    def extract_second_stream_feature(
        self,
        input_tensor,
    ):
        # 載入第二流模型
        model = self.load_second_stream()
        # 將輸入的 Tensor 移動到模型所在的裝置
        input_tensor = input_tensor.to(
            self.device
        )

        # 關閉梯度計算以節省記憶體與加速推論
        with torch.no_grad():
            # 進行前向傳播提取特徵
            feature = model(input_tensor)

        # 印出第二流提取出的特徵形狀
        print(
            "第二流 Inception 4c shape：",
            tuple(feature.shape),
        )

        # 回傳特徵
        return feature

    # 定義擷取第三流特徵的方法
    def extract_third_stream_feature(
        self,
        input_tensor,
    ):
        # 第三流 Gradient + VGG16 特徵擷取。
        # 輸入：[1, 3, 2048, 2448]，實際尺寸仍以 RGBVGG16Model 的 pooling 層數為準。

        # 載入第三流模型
        model = self.load_third_stream()
        # 將輸入的 Tensor 移動到模型所在的裝置
        input_tensor = input_tensor.to(
            self.device
        )

        # 關閉梯度計算以節省記憶體與加速推論
        with torch.no_grad():
            # 進行前向傳播提取特徵
            feature = model(input_tensor)

        # 印出第三流提取出的特徵形狀
        print(
            "第三流 conv5_3 shape：",
            tuple(feature.shape),
        )
        # 回傳特徵
        return feature
    # 檢查特徵融合的shape是否一致 
    @staticmethod
    def validate_fusion_shapes(
        feature_rgb_vgg16,
        feature_rgb_googlenet,
        feature_gradient_vgg16,
    ):
        """
        驗證三流特徵是否可做逐位置融合。
        """

        features = {
            "第一流 RGB + VGG16": (
                feature_rgb_vgg16
            ),
            "第二流 RGB + GoogLeNet": (
                feature_rgb_googlenet
            ),
            "第三流 Gradient + VGG16": (
                feature_gradient_vgg16
            ),
        }

        for stream_name, feature in features.items():
            if not isinstance(
                feature,
                torch.Tensor,
            ):
                raise TypeError(
                    f"{stream_name} 不是 torch.Tensor。"
                )

            if feature.ndim != 4:
                raise ValueError(
                    f"{stream_name} 必須是 "
                    f"[B, C, H, W]，"
                    f"目前為："
                    f"{tuple(feature.shape)}"
                )

            if not torch.isfinite(
                feature
            ).all():
                raise ValueError(
                    f"{stream_name} 包含 NaN 或 Inf。"
                )

        reference_shape = tuple(
            feature_rgb_vgg16.shape
        )

        second_shape = tuple(
            feature_rgb_googlenet.shape
        )

        third_shape = tuple(
            feature_gradient_vgg16.shape
        )

        if not (
            reference_shape
            == second_shape
            == third_shape
        ):
            raise ValueError(
                "三流特徵 shape 不一致，"
                "無法執行逐位置融合。\n"
                f"第一流：{reference_shape}\n"
                f"第二流：{second_shape}\n"
                f"第三流：{third_shape}"
            )

        reference_device = (
            feature_rgb_vgg16.device
        )

        if (
            feature_rgb_googlenet.device
            != reference_device
            or feature_gradient_vgg16.device
            != reference_device
        ):
            raise ValueError(
                "三流特徵不在相同 device。\n"
                f"第一流："
                f"{feature_rgb_vgg16.device}\n"
                f"第二流："
                f"{feature_rgb_googlenet.device}\n"
                f"第三流："
                f"{feature_gradient_vgg16.device}"
            )

        expected_channels = 512
        expected_height = 128
        expected_width = 153

        _, channels, height, width = (
            reference_shape
        )

        if (
            channels != expected_channels
            or height != expected_height
            or width != expected_width
        ):
            raise ValueError(
                "三流 shape 雖一致，"
                "但不符合預期特徵尺寸。\n"
                "預期："
                "[B, 512, 128, 153]\n"
                f"實際：{reference_shape}"
            )
    # 三流特徵融合區塊
    def extract_fused_feature(
        self,
        rgb_tensor,
        gradient_tensor,
    ):
        """
        同時執行第一流、第二流、第三流特徵擷取，
        並將三組特徵送入 FeatureFusionModel。

        Parameters
        ----------
        rgb_tensor:
            原始 RGB 影像 Tensor。
            Shape 預期為：
                [B, 3, 2048, 2448]

        gradient_tensor:
            Gradient 影像 Tensor。
            Shape 預期為：
                [B, 3, 2048, 2448]

        Returns
        -------
        dict
            包含三流原始特徵及融合後特徵。
        """

        # 確保三個模型均已載入
        self.load_first_stream()
        self.load_second_stream()
        self.load_third_stream()

        # 將輸入移至共同裝置
        rgb_tensor = rgb_tensor.to(
            self.device
        )

        gradient_tensor = gradient_tensor.to(
            self.device
        )

        # 三流皆採推論模式
        self.first_stream_model.eval()
        self.second_stream_model.eval()
        self.third_stream_model.eval()

        # 關閉梯度計算
        with torch.inference_mode():
            # 第一流：RGB + VGG16
            feature_rgb_vgg16 = (
                self.first_stream_model(
                    rgb_tensor
                )
            )

            # 第二流：RGB + GoogLeNet
            feature_rgb_googlenet = (
                self.second_stream_model(
                    rgb_tensor
                )
            )

            # 第三流：Gradient + VGG16
            feature_gradient_vgg16 = (
                self.third_stream_model(
                    gradient_tensor
                )
            )

            # 檢查三流 shape
            self.validate_fusion_shapes(
                feature_rgb_vgg16,
                feature_rgb_googlenet,
                feature_gradient_vgg16,
            )

            # 三流特徵融合
            fused_feature = (
                self.feature_fusion_model(
                    feature_rgb_vgg16=(
                        feature_rgb_vgg16
                    ),
                    feature_rgb_googlenet=(
                        feature_rgb_googlenet
                    ),
                    feature_gradient_vgg16=(
                        feature_gradient_vgg16
                    ),
                )
            )

        print(
            "第一流 shape：",
            tuple(feature_rgb_vgg16.shape),
        )

        print(
            "第二流 shape：",
            tuple(feature_rgb_googlenet.shape),
        )

        print(
            "第三流 shape：",
            tuple(feature_gradient_vgg16.shape),
        )

        print(
            "融合後 shape：",
            tuple(fused_feature.shape),
        )

        return {
            "rgb_vgg16": feature_rgb_vgg16,
            "rgb_googlenet": (
                feature_rgb_googlenet
            ),
            "gradient_vgg16": (
                feature_gradient_vgg16
            ),
            "fused_feature": fused_feature,
        }

    # ==================================================
    # Feature map 工具區塊
    # ==================================================
    # 定義正規化灰階特徵圖的靜態方法
    @staticmethod
    def normalize_graymap(feature_map):
        # 取得特徵圖中的最小值
        feature_min = float(
            feature_map.min()
        )
        # 取得特徵圖中的最大值
        feature_max = float(
            feature_map.max()
        )

        # 如果最大與最小值差距極小，則直接回傳全零陣列避免除以零
        if feature_max - feature_min < 1e-8:
            return np.zeros_like(
                feature_map,
                dtype=np.float32,
            )

        # 將特徵圖數值線性縮放到 0~1 之間並回傳
        return (
            feature_map - feature_min
        ) / (
            feature_max - feature_min
        )

    # 定義儲存灰階特徵圖的靜態方法
    @staticmethod
    def save_graymap(
        graymap,
        save_path,
    ):
        # 將儲存路徑轉為 Path 物件
        save_path = Path(save_path)

        # 確保儲存路徑的父資料夾存在，若無則建立
        save_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 將 0~1 的浮點數轉為 0~255 的 8-bit 整數型態
        gray_uint8 = (
            graymap * 255
        ).clip(
            0,
            255,
        ).astype(
            np.uint8
        )

        # 使用 PIL 將陣列轉換為灰階影像 (mode="L") 並存檔
        Image.fromarray(
            gray_uint8,
            mode="L",
        ).save(
            save_path
        )

    # 定義儲存指定通道特徵圖的方法
    def save_selected_feature_graymaps(
        self,
        feature,
        save_dir,
        image_stem,
        channel_indices=None,
    ):
        # 將儲存資料夾轉為 Path 物件
        save_dir = Path(save_dir)

        # 確保儲存資料夾存在，若無則建立
        save_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 確保特徵張量是四維的 [B, C, H, W]
        if feature.ndim != 4:
            # 若不是四維則拋出錯誤
            raise ValueError(
                "feature 必須為 [B, C, H, W]，"
                f"目前為：{tuple(feature.shape)}"
            )

        # 取出 batch 中的第一個特徵，並轉為 NumPy 陣列
        feature_np = (
            feature.detach()
            .cpu()
            .numpy()[0]
        )

        # 取得總通道數
        total_channels = (
            feature_np.shape[0]
        )

        # 若未指定欲儲存的通道，則預設儲存前五個通道
        if channel_indices is None:
            channel_indices = [
                0,
                1,
                2,
                3,
                4,
            ]

        # 初始化儲存路徑清單
        saved_paths = []

        # 走訪欲儲存的每個通道索引
        for channel_idx in channel_indices:
            # 檢查通道索引是否在合法範圍內
            if not 0 <= channel_idx < total_channels:
                # 若不存在則印出提示並跳過
                print(
                    f"略過不存在的 channel："
                    f"{channel_idx}"
                )
                continue

            # 取出單一通道的特徵圖
            single_feature_map = (
                feature_np[channel_idx]
            )

            # 對單一特徵圖進行正規化
            graymap = self.normalize_graymap(
                single_feature_map
            )

            # 組合該通道特徵圖的儲存路徑
            save_path = (
                save_dir
                / (
                    f"{image_stem}_channel_"
                    f"{channel_idx:03d}_graymap.png"
                )
            )

            # 呼叫靜態方法將特徵圖存檔
            self.save_graymap(
                graymap,
                save_path,
            )

            # 將存檔路徑加入清單中
            saved_paths.append(
                str(save_path)
            )

        # 回傳所有存檔路徑
        return saved_paths

    # 定義計算特徵統計數據的靜態方法
    @staticmethod
    def calculate_feature_metrics(
        feature,
    ):
        # 將特徵從 GPU 移至 CPU 並轉為 NumPy 陣列
        feature_np = (
            feature.detach()
            .cpu()
            .numpy()
        )

        # 計算並回傳各項統計數據字典
        return {
            # 記錄特徵的形狀
            "feature_shape": str(
                tuple(feature_np.shape)
            ),
            # 計算特徵的平均值
            "feature_mean": float(
                np.mean(feature_np)
            ),
            # 計算特徵的標準差
            "feature_std": float(
                np.std(feature_np)
            ),
            # 記錄特徵的最小值
            "feature_min": float(
                np.min(feature_np)
            ),
            # 記錄特徵的最大值
            "feature_max": float(
                np.max(feature_np)
            ),
            # 計算特徵的 L1 範數 (絕對值總和)
            "feature_l1": float(
                np.sum(np.abs(feature_np))
            ),
            # 計算特徵的 L2 範數 (平方和開根號)
            "feature_l2": float(
                np.sqrt(
                    np.sum(feature_np ** 2)
                )
            ),
            # 計算非零數值佔整體的比例
            "nonzero_ratio": float(
                np.count_nonzero(feature_np)
                / feature_np.size
            ),
        }

    # 定義尋找資料夾內所有圖片的方法
    def find_image_paths(
        self,
        image_folder,
    ):
        # 將輸入路徑轉為 Path 物件
        image_folder = Path(
            image_folder
        )

        # 檢查圖片資料夾是否存在
        if not image_folder.exists():
            # 若不存在則拋出錯誤
            raise FileNotFoundError(
                f"找不到圖片資料夾："
                f"{image_folder}"
            )

        # 檢查該路徑是否為資料夾
        if not image_folder.is_dir():
            # 若不是資料夾則拋出錯誤
            raise NotADirectoryError(
                f"輸入路徑不是資料夾："
                f"{image_folder}"
            )

        # 遞迴搜尋資料夾內所有符合副檔名的圖片，並進行排序
        image_paths = sorted(
            path
            for path in image_folder.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower()
                in self.IMAGE_EXTENSIONS
            )
        )

        # 若找不到任何圖片則拋出錯誤
        if not image_paths:
            raise FileNotFoundError(
                f"資料夾內找不到圖片："
                f"{image_folder}"
            )

        # 回傳找到的圖片路徑清單
        return image_paths

    # ==================================================
    # 共用批次流程區塊
    # ==================================================
    # 定義底層共用的批次提取特徵方法
    def _extract_stream_folder(
        self,
        image_folder,
        output_dir,
        stream_key,
        stream_name,
        model_name,
        feature_extractor,
        channel_indices=None,
    ):
        # 將輸出路徑轉為 Path 物件
        output_dir = Path(
            output_dir
        )

        # 定義灰階特徵圖的儲存子資料夾
        feature_map_dir = (
            output_dir / "graymaps"
        )

        # 確保灰階特徵圖資料夾存在，若無則建立
        feature_map_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 取得該資料夾下所有的圖片路徑
        image_paths = self.find_image_paths(
            image_folder
        )

        # 初始化儲存結果數據的清單
        results = []
        # 初始化最後一次的特徵形狀變數
        last_feature_shape = None

        # 逐一處理每一張圖片
        for image_number, image_path in enumerate(
            image_paths,
            start=1,
        ):
            # 印出目前的處理進度
            print(
                f"[{stream_name}] "
                f"{image_number}/{len(image_paths)} "
                f"處理：{image_path.name}"
            )

            # 記錄整體處理的起始時間
            total_start = (
                time.perf_counter()
            )

            # 記錄前處理的起始時間
            preprocess_start = (
                time.perf_counter()
            )

            # 將圖片讀取並轉換為 Tensor
            input_tensor = (
                self.load_image_as_tensor(
                    image_path
                )
            )

            # 計算前處理所花費的時間
            preprocess_time = (
                time.perf_counter()
                - preprocess_start
            )

            # 記錄推論的起始時間
            inference_start = (
                time.perf_counter()
            )

            # 使用指定的提取器進行特徵提取
            feature = feature_extractor(
                input_tensor
            )

            # 若使用 CUDA，則需同步以確保時間計算準確
            if str(self.device).startswith(
                "cuda"
            ):
                torch.cuda.synchronize()

            # 計算模型推論所花費的時間
            inference_time = (
                time.perf_counter()
                - inference_start
            )

            # 更新最後一次的特徵形狀紀錄
            last_feature_shape = tuple(
                feature.shape
            )

            # 記錄儲存特徵圖的起始時間
            save_start = (
                time.perf_counter()
            )

            # 將選擇的通道特徵圖存檔並取得路徑清單
            saved_graymaps = (
                self.save_selected_feature_graymaps(
                    feature=feature,
                    save_dir=feature_map_dir,
                    image_stem=image_path.stem,
                    channel_indices=channel_indices,
                )
            )

            # 計算儲存特徵圖所花費的時間
            save_time = (
                time.perf_counter()
                - save_start
            )

            # 記錄計算統計指標的起始時間
            metrics_start = (
                time.perf_counter()
            )

            # 計算特徵的各項統計指標
            metrics = (
                self.calculate_feature_metrics(
                    feature
                )
            )

            # 計算統計指標所花費的時間
            metrics_time = (
                time.perf_counter()
                - metrics_start
            )

            # 計算處理此張圖片的總時間
            total_time = (
                time.perf_counter()
                - total_start
            )

            # 將各種 Metadata 加入統計指標字典中
            metrics.update({
                # 記錄圖片名稱
                "image_name": image_path.name,
                # 記錄圖片完整路徑
                "image_path": str(image_path),
                # 記錄流的辨識碼
                "stream_key": stream_key,
                # 記錄流的顯示名稱
                "stream_name": stream_name,
                # 記錄使用的模型名稱
                "model_name": model_name,
                # 記錄存檔的灰階圖數量
                "saved_graymap_count": len(
                    saved_graymaps
                ),
                # 記錄存檔的灰階圖路徑字串
                "saved_graymap_paths": " | ".join(
                    saved_graymaps
                ),
                # 記錄前處理耗時，四捨五入至小數後六位
                "preprocess_time_sec": round(
                    preprocess_time,
                    6,
                ),
                # 記錄推論耗時，四捨五入至小數後六位
                "inference_time_sec": round(
                    inference_time,
                    6,
                ),
                # 記錄存檔耗時，四捨五入至小數後六位
                "graymap_save_time_sec": round(
                    save_time,
                    6,
                ),
                # 記錄指標計算耗時，四捨五入至小數後六位
                "metrics_time_sec": round(
                    metrics_time,
                    6,
                ),
                # 記錄總耗時，四捨五入至小數後六位
                "total_time_sec": round(
                    total_time,
                    6,
                ),
            })

            # 將該張圖片的指標字典加入總結果清單中
            results.append(metrics)

            # 手動刪除 input_tensor 以釋放記憶體
            del input_tensor
            # 手動刪除 feature 以釋放記憶體
            del feature

            # 如果使用 CUDA，則清空快取避免記憶體洩漏
            if str(self.device).startswith(
                "cuda"
            ):
                torch.cuda.empty_cache()

        # 設定匯出 CSV 檔案的路徑
        csv_path = (
            output_dir
            / f"{stream_key}_feature_metrics.csv"
        )

        # 定義 CSV 檔案的標題欄位順序
        fieldnames = [
            "image_name",
            "image_path",
            "stream_key",
            "stream_name",
            "model_name",
            "feature_shape",
            "feature_mean",
            "feature_std",
            "feature_min",
            "feature_max",
            "feature_l1",
            "feature_l2",
            "nonzero_ratio",
            "saved_graymap_count",
            "saved_graymap_paths",
            "preprocess_time_sec",
            "inference_time_sec",
            "graymap_save_time_sec",
            "metrics_time_sec",
            "total_time_sec",
        ]

        # 開啟 CSV 檔案進行寫入，設定編碼為 utf-8-sig 以支援 Excel
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as csv_file:
            # 建立 DictWriter 實例
            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )

            # 寫入 CSV 標題列
            writer.writeheader()
            # 寫入所有圖片的統計結果資料
            writer.writerows(results)

        # 回傳包含執行細節的摘要字典
        return {
            # 記錄處理的圖片總數
            "image_count": len(
                image_paths
            ),
            # 記錄輸出資料夾路徑
            "output_dir": str(
                output_dir
            ),
            # 記錄灰階特徵圖的儲存資料夾路徑
            "graymap_dir": str(
                feature_map_dir
            ),
            # 重複記錄特徵圖儲存資料夾路徑
            "feature_map_dir": str(
                feature_map_dir
            ),
            # 記錄匯出的 CSV 檔案路徑
            "csv_path": str(
                csv_path
            ),
            # 記錄最後一批特徵的形狀
            "feature_shape": (
                last_feature_shape
            ),
            # 記錄流的辨識碼
            "stream_key": stream_key,
            # 記錄流的顯示名稱
            "stream_name": stream_name,
            # 記錄使用的模型名稱
            "model_name": model_name,
            # 記錄所有圖片的統計結果
            "results": results,
        }

    # ==================================================
    # 各流資料夾介面區塊
    # ==================================================
    # 定義對第一流處理整個資料夾的方法
    def extract_first_stream_folder(
        self,
        image_folder,
        output_dir,
        channel_indices=None,
    ):
        # 確保第一流模型已經載入
        self.load_first_stream()

        # 呼叫共用批次流程並回傳結果
        return self._extract_stream_folder(
            image_folder=image_folder,
            output_dir=output_dir,
            stream_key="rgb_vgg16",
            stream_name="第一流 RGB + VGG16",
            model_name=(
                "RGB + VGG16-like conv5_3"
            ),
            feature_extractor=(
                self.extract_first_stream_feature
            ),
            channel_indices=channel_indices,
        )

    # 定義對第二流處理整個資料夾的方法
    def extract_second_stream_folder(
        self,
        image_folder,
        output_dir,
        channel_indices=None,
    ):
        # 確保第二流模型已經載入
        self.load_second_stream()

        # 呼叫共用批次流程並回傳結果
        return self._extract_stream_folder(
            image_folder=image_folder,
            output_dir=output_dir,
            stream_key="rgb_googlenet",
            stream_name=(
                "第二流 RGB + GoogLeNet"
            ),
            model_name=(
                "RGB + GoogLeNet Inception 4c"
            ),
            feature_extractor=(
                self.extract_second_stream_feature
            ),
            channel_indices=channel_indices,
        )

    # 定義對第三流處理整個資料夾的方法
    def extract_third_stream_folder(
        self,
        image_folder,
        output_dir,
        channel_indices=None,
    ):
        # 第三流資料夾特徵擷取。
        # 確保第三流模型已經載入
        self.load_third_stream()

        # 呼叫共用批次流程並回傳結果
        return self._extract_stream_folder(
            image_folder=image_folder,
            output_dir=output_dir,
            stream_key="gradient_vgg16",
            stream_name=(
                "第三流 Gradient + VGG16"
            ),
            model_name=(
                "Gradient + VGG16-like conv5_3"
            ),
            feature_extractor=(
                self.extract_third_stream_feature
            ),
            channel_indices=channel_indices,
        )

    # 定義回傳模型管理員狀態摘要的方法
    def summary(self):
        # 回傳包含設備與三流狀態的字典
        return {
            # 記錄目前使用的運算裝置
            "device": self.device,
            # 記錄第一流的摘要資訊
            "first_stream": {
                "status": (
                    self.first_stream_status
                ),
                "model_name": (
                    "RGB + VGG16-like conv5_3"
                ),
            },
            # 記錄第二流的摘要資訊
            "second_stream": {
                "status": (
                    self.second_stream_status
                ),
                "model_name": (
                    "RGB + GoogLeNet Inception 4c"
                ),
            },
            # 記錄第三流的摘要資訊
            "third_stream": {
                "status": (
                    self.third_stream_status
                ),
                "model_name": (
                    "Gradient + VGG16-like conv5_3"
                ),
            },
            # 紀錄特徵融合的摘要資訊
            "feature_fusion": {
                "method": (
                    self.feature_fusion_model
                    .method
                    .value
                ),
                "wavelet": (
                    self.feature_fusion_model.wavelet
                ),
                "wavelet_level": (
                    self.feature_fusion_model
                    .wavelet_level
                ),
            },
        }