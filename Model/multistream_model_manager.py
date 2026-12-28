# 從 pathlib 模組匯入 Path 類別用於處理檔案路徑。
from pathlib import Path
# 匯入 csv 模組用於讀寫 CSV 檔案。
import csv
# 匯入 time 模組用於計算程式執行時間。
import time

# 匯入 numpy 套件並設定別名為 np 用於數值陣列運算。
import numpy as np
# 匯入 PyTorch 核心函式庫用於建立張量與執行模型推論。
import torch
# 從 Pillow 套件匯入 Image 模組用於讀取與轉換影像格式。
from PIL import Image

# 從 Model.rgb_vgg16_model 模組匯入第一流彩色影像 VGG16 模型類別。
from Model.rgb_vgg16_model import RGBVGG16Model
# 從 Model.rgb_googlenet_model 模組匯入第二流彩色影像 GoogLeNet 模型類別。
from Model.rgb_googlenet_model import RGBGoogLeNetModel
# 從 Model.gradient_vgg16_model 模組匯入第三流梯度影像 VGG16 模型類別。
from Model.gradient_vgg16_model import GradientVGG16Model
# 從 Model.feature_fusion_model 模組匯入特徵融合模型與融合方法列舉。
from Model.feature_fusion_model import (
    # 匯入三流特徵融合模型類別。
    FeatureFusionModel,
    # 匯入特徵融合演算法列舉型別。
    FusionMethod,
)

# 定義管理三路特徵的模型載入、擷取、融合與批次輸出的類別。
class MultiStreamModelManager:

    # 定義系統支援讀取的小寫影像副檔名集合。
    IMAGE_EXTENSIONS = {
        # 支援 .jpg 格式副檔名。
        ".jpg",
        # 支援 .jpeg 格式副檔名。
        ".jpeg",
        # 支援 .png 格式副檔名。
        ".png",
        # 支援 .bmp 格式副檔名。
        ".bmp",
        # 支援 .webp 格式副檔名。
        ".webp",
        # 支援 .tif 格式副檔名。
        ".tif",
        # 支援 .tiff 格式副檔名。
        ".tiff",
    }

    # 定義初始化方法並設定硬體運算裝置與各流模型狀態。
    def __init__(self, device=None):
        # 若未指定運算裝置則自動偵測 CUDA 是否可用否則採用 CPU。
        self.device = device or (
            # 當 CUDA 可用時選擇 cuda 否則選擇 cpu。
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # 初始化第一流彩色 VGG16 模型變數為 None。
        self.first_stream_model = None
        # 初始化第二流彩色 GoogLeNet 模型變數為 None。
        self.second_stream_model = None
        # 初始化第三流梯度 VGG16 模型變數為 None。
        self.third_stream_model = None

        # 設定第一流模型的初始載入狀態字串為尚未載入。
        self.first_stream_status = "not_loaded"
        # 設定第二流模型的初始載入狀態字串為尚未載入。
        self.second_stream_status = "not_loaded"
        # 設定第三流模型的初始載入狀態字串為尚未載入。
        self.third_stream_status = "not_loaded"

        # 實例化特徵融合模型並預設採用五層 db1 小波融合方法。
        self.feature_fusion_model = FeatureFusionModel(
            # 指定特徵融合方法為小波變換融合。
            method=FusionMethod.WAVELET,
            # 指定小波基底函數名稱為 db1。
            wavelet="db1",
            # 指定小波分解層數為 5 層。
            wavelet_level=5,
        )

    # 定義按需延遲載入第一流彩色 VGG16 模型的方法。
    def load_first_stream(self):
        # 僅在第一流模型尚未實例化時執行模型建立與載入。
        if self.first_stream_model is None:
            # 實例化無預訓練且不凍結參數的 RGBVGG16 模型並搬移至目標裝置。
            self.first_stream_model = RGBVGG16Model(
                # 設定不載入 ImageNet 預訓練權重。
                pretrained=False,
                # 設定不凍結骨幹網路參數。
                freeze_backbone=False,
            ).to(self.device)

            # 將第一流模型切換為評估模式以停用訓練專用層行為。
            self.first_stream_model.eval()
            # 更新第一流模型的載入狀態為已載入。
            self.first_stream_status = "loaded"

        # 回傳已準備就緒的第一流模型實例。
        return self.first_stream_model

    # 定義按需延遲載入第二流彩色 GoogLeNet 模型的方法。
    def load_second_stream(self):
        # 僅在第二流模型尚未實例化時執行模型建立與載入。
        if self.second_stream_model is None:
            # 實例化不凍結參數的 RGBGoogLeNet 模型並搬移至目標裝置。
            self.second_stream_model = RGBGoogLeNetModel(
                # 設定不凍結骨幹網路參數。
                freeze_backbone=False,
            ).to(self.device)

            # 將第二流模型切換為評估模式以準備推論。
            self.second_stream_model.eval()
            # 更新第二流模型的載入狀態為已載入。
            self.second_stream_status = "loaded"

        # 回傳已準備就緒的第二流模型實例。
        return self.second_stream_model

    # 定義按需延遲載入第三流梯度 VGG16 模型的方法。
    def load_third_stream(self):
        # 僅在第三流模型尚未實例化時執行模型建立與載入。
        if self.third_stream_model is None:
            # 實例化無預訓練且不凍結參數的 GradientVGG16 模型並搬移至目標裝置。
            self.third_stream_model = GradientVGG16Model(
                # 設定不載入預訓練權重。
                pretrained=False,
                # 設定不凍結骨幹網路參數。
                freeze_backbone=False,
            ).to(self.device)

            # 將第三流模型切換為評估模式以準備推論。
            self.third_stream_model.eval()
            # 更新第三流模型的載入狀態為已載入。
            self.third_stream_status = "loaded"

        # 回傳已準備就緒的第三流模型實例。
        return self.third_stream_model

    # 定義保留原始影像解析度並轉換為標準化四維批次張量的方法。
    def load_image_as_tensor(self, image_path):
        
        # 將傳入的影像路徑參數轉換為 Path 物件。
        image_path = Path(image_path)

        # 檢查指定路徑的影像檔案是否存在。
        if not image_path.exists():
            # 若檔案不存在則拋出找不到檔案錯誤。
            raise FileNotFoundError(
                # 組合包含遺失檔案路徑的錯誤提示訊息。
                f"找不到圖片：{image_path}"
            )

        # 使用上下文管理器安全開啟圖片檔案。
        with Image.open(image_path) as image:
            # 將圖片統一轉換為三通道 RGB 色彩空間。
            image = image.convert("RGB")

            # 將圖片轉為單精度浮點數 NumPy 陣列並將像素值縮放至 0 到 1 之間。
            image_np = np.asarray(
                # 傳入已轉換為 RGB 的影像物件。
                image,
                # 指定陣列元素資料型別為 float32。
                dtype=np.float32,
            ) / 255.0

        # 定義 ImageNet 資料集各色彩通道的標準化平均值陣列。
        mean = np.array(
            # 依序設定紅綠藍三通道的平均值。
            [0.485, 0.456, 0.406],
            # 指定陣列元素資料型別為 float32。
            dtype=np.float32,
        )

        # 定義 ImageNet 資料集各色彩通道的標準化標準差陣列。
        std = np.array(
            # 依序設定紅綠藍三通道的標準差。
            [0.229, 0.224, 0.225],
            # 指定陣列元素資料型別為 float32。
            dtype=np.float32,
        )

        # 對影像陣列執行 Z-score 標準化減去平均值後除以標準差。
        image_np = (
            # 計算像素陣列與通道平均值的差值。
            image_np - mean
        ) / std

        # 將標準化後的 NumPy 陣列轉換為 PyTorch 張量。
        tensor = torch.from_numpy(
            # 傳入標準化後的影像 NumPy 陣列。
            image_np
        )

        # 將張量維度順序從高寬通道調整為通道高寬並確保記憶體連續。
        tensor = tensor.permute(
            # 將原本索引 2 的通道維度移至最前面。
            2,
            # 將原本索引 0 的高度維度移至第二位。
            0,
            # 將原本索引 1 的寬度維度移至第三位。
            1,
        ).contiguous()

        # 在張量最前面插入長度為 1 的批次維度以符合模型輸入格式。
        tensor = tensor.unsqueeze(0)

        # 回傳完成前處理的四維影像批次張量。
        return tensor

    # 定義使用第一流模型擷取彩色影像 VGG16 特徵的方法。
    def extract_first_stream_feature(
        self,
        # 接收前處理完成的輸入影像張量。
        input_tensor,
    ):
        # 確保並取得已載入的第一流模型實例。
        model = self.load_first_stream()
        # 將輸入影像張量搬移至模型所在的運算裝置。
        input_tensor = input_tensor.to(
            # 指定目標硬體運算裝置。
            self.device
        )

        # 關閉梯度追蹤以減少記憶體消耗並加速前向推論。
        with torch.no_grad():
            # 將輸入張量送入第一流模型計算 conv5_3 特徵圖。
            feature = model(input_tensor)

        # 印出第一流模型輸出特徵張量的維度形狀。
        print(
            # 顯示第一流特徵形狀的提示標籤。
            "第一流 conv5_3 shape：",
            # 將張量形狀轉換為元組並輸出。
            tuple(feature.shape),
        )

        # 回傳擷取到的第一流特徵張量。
        return feature

    # 定義使用第二流模型擷取彩色影像 GoogLeNet 特徵的方法。
    def extract_second_stream_feature(
        self,
        # 接收前處理完成的輸入影像張量。
        input_tensor,
    ):
        # 確保並取得已載入的第二流模型實例。
        model = self.load_second_stream()
        # 將輸入影像張量搬移至模型所在的運算裝置。
        input_tensor = input_tensor.to(
            # 指定目標硬體運算裝置。
            self.device
        )

        # 關閉梯度追蹤以減少記憶體消耗並加速前向推論。
        with torch.no_grad():
            # 將輸入張量送入第二流模型計算 Inception 4c 特徵圖。
            feature = model(input_tensor)

        # 印出第二流模型輸出特徵張量的維度形狀。
        print(
            # 顯示第二流特徵形狀的提示標籤。
            "第二流 Inception 4c shape：",
            # 將張量形狀轉換為元組並輸出。
            tuple(feature.shape),
        )

        # 回傳擷取到的第二流特徵張量。
        return feature

    # 定義使用第三流模型擷取梯度影像 VGG16 特徵的方法。
    def extract_third_stream_feature(
        self,
        # 接收梯度影像的輸入張量。
        input_tensor,
    ):

        # 確保並取得已載入的第三流模型實例。
        model = self.load_third_stream()
        # 將輸入梯度張量搬移至模型所在的運算裝置。
        input_tensor = input_tensor.to(
            # 指定目標硬體運算裝置。
            self.device
        )

        # 關閉梯度追蹤以減少記憶體消耗並加速前向推論。
        with torch.no_grad():
            # 將梯度張量送入第三流模型計算 conv5_3 特徵圖。
            feature = model(input_tensor)

        # 印出第三流模型輸出特徵張量的維度形狀。
        print(
            # 顯示第三流特徵形狀的提示標籤。
            "第三流 conv5_3 shape：",
            # 將張量形狀轉換為元組並輸出。
            tuple(feature.shape),
        )
        # 回傳擷取到的第三流特徵張量。
        return feature
    # 定義驗證三路特徵張量格式、數值有效性與維度一致性的靜態方法。
    @staticmethod
    def validate_fusion_shapes(
        # 接收第一流彩色 VGG16 特徵張量。
        feature_rgb_vgg16,
        # 接收第二流彩色 GoogLeNet 特徵張量。
        feature_rgb_googlenet,
        # 接收第三流梯度 VGG16 特徵張量。
        feature_gradient_vgg16,
    ):
        # 方法文件字串說明此方法用於檢查三路特徵是否符合逐位置融合條件。
        """
        驗證三流特徵是否可做逐位置融合。
        """

        # 建立包含三流名稱與對應特徵張量的對照字典以便逐一檢查。
        features = {
            # 對應第一流彩色 VGG16 特徵。
            "第一流 RGB + VGG16": (
                feature_rgb_vgg16
            ),
            # 對應第二流彩色 GoogLeNet 特徵。
            "第二流 RGB + GoogLeNet": (
                feature_rgb_googlenet
            ),
            # 對應第三流梯度 VGG16 特徵。
            "第三流 Gradient + VGG16": (
                feature_gradient_vgg16
            ),
        }

        # 逐一檢查三流特徵的物件型別、維度數量與數值有限性。
        for stream_name, feature in features.items():
            # 確認該特徵物件確實為 PyTorch 張量實例。
            if not isinstance(
                feature,
                torch.Tensor,
            ):
                # 若型別不符則拋出型別錯誤。
                raise TypeError(
                    f"{stream_name} 不是 torch.Tensor。"
                )

            # 確認特徵張量必須為包含批次、通道、高度與寬度的四維張量。
            if feature.ndim != 4:
                # 若維度數不為 4 則拋出數值錯誤並顯示目前形狀。
                raise ValueError(
                    f"{stream_name} 必須是 "
                    f"[B, C, H, W]，"
                    f"目前為："
                    f"{tuple(feature.shape)}"
                )

            # 確認張量內所有元素皆為有限數值而不包含無效值或無窮大。
            if not torch.isfinite(
                feature
            ).all():
                # 若含有 NaN 或 Inf 則拋出數值錯誤。
                raise ValueError(
                    f"{stream_name} 包含 NaN 或 Inf。"
                )

        # 取得第一流特徵張量的形狀作為基準參考形狀。
        reference_shape = tuple(
            feature_rgb_vgg16.shape
        )

        # 取得第二流特徵張量的維度形狀元組。
        second_shape = tuple(
            feature_rgb_googlenet.shape
        )

        # 取得第三流特徵張量的維度形狀元組。
        third_shape = tuple(
            feature_gradient_vgg16.shape
        )

        # 檢查三路特徵張量的維度形狀是否完全相同。
        if not (
            reference_shape
            == second_shape
            == third_shape
        ):
            # 若任兩流形狀不一致則拋出錯誤並列出三流各自形狀。
            raise ValueError(
                "三流特徵 shape 不一致，"
                "無法執行逐位置融合。\n"
                f"第一流：{reference_shape}\n"
                f"第二流：{second_shape}\n"
                f"第三流：{third_shape}"
            )

        # 取得第一流特徵張量所在的硬體裝置作為基準裝置。
        reference_device = (
            feature_rgb_vgg16.device
        )

        # 檢查第二流與第三流特徵是否皆位於與第一流相同的運算裝置上。
        if (
            feature_rgb_googlenet.device
            != reference_device
            or feature_gradient_vgg16.device
            != reference_device
        ):
            # 若三流位於不同運算裝置則拋出錯誤並列出各自裝置。
            raise ValueError(
                "三流特徵不在相同 device。\n"
                f"第一流："
                f"{feature_rgb_vgg16.device}\n"
                f"第二流："
                f"{feature_rgb_googlenet.device}\n"
                f"第三流："
                f"{feature_gradient_vgg16.device}"
            )

        # 設定預期的特徵通道數為 512。
        expected_channels = 512
        # 設定預期的特徵圖高度為 128。
        expected_height = 128
        # 設定預期的特徵圖寬度為 153。
        expected_width = 153

        # 從基準形狀元組中解包出通道數、高度與寬度。
        _, channels, height, width = (
            reference_shape
        )

        # 檢查通道數、高度與寬度是否皆符合系統預期的固定特徵尺寸。
        if (
            channels != expected_channels
            or height != expected_height
            or width != expected_width
        ):
            # 若特徵尺寸與預期規格不符則拋出數值錯誤。
            raise ValueError(
                "三流 shape 雖一致，"
                "但不符合預期特徵尺寸。\n"
                "預期："
                "[B, 512, 128, 153]\n"
                f"實際：{reference_shape}"
            )
    # 定義同時執行三路特徵擷取並進行特徵融合的方法。
    def extract_fused_feature(
        self,
        # 接收原始彩色影像張量。
        rgb_tensor,
        # 接收梯度影像張量。
        gradient_tensor,
    ):
        # 方法文件字串說明輸入張量規格與回傳包含四組特徵的字典結構。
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

        # 確保第一流模型已載入記憶體。
        self.load_first_stream()
        # 確保第二流模型已載入記憶體。
        self.load_second_stream()
        # 確保第三流模型已載入記憶體。
        self.load_third_stream()

        # 將彩色影像張量移動至指定的共同運算裝置。
        rgb_tensor = rgb_tensor.to(
            # 指定目標硬體裝置。
            self.device
        )

        # 將梯度影像張量移動至指定的共同運算裝置。
        gradient_tensor = gradient_tensor.to(
            # 指定目標硬體裝置。
            self.device
        )

        # 將第一流模型設定為評估模式。
        self.first_stream_model.eval()
        # 將第二流模型設定為評估模式。
        self.second_stream_model.eval()
        # 將第三流模型設定為評估模式。
        self.third_stream_model.eval()

        # 啟用無梯度推論模式以提升前向傳播與融合運算效能。
        with torch.inference_mode():
            # 透過第一流模型擷取彩色影像的 VGG16 特徵。
            feature_rgb_vgg16 = (
                self.first_stream_model(
                    rgb_tensor
                )
            )

            # 透過第二流模型擷取彩色影像的 GoogLeNet 特徵。
            feature_rgb_googlenet = (
                self.second_stream_model(
                    rgb_tensor
                )
            )

            # 透過第三流模型擷取梯度影像的 VGG16 特徵。
            feature_gradient_vgg16 = (
                self.third_stream_model(
                    gradient_tensor
                )
            )

            # 驗證三組擷取出的特徵張量是否符合融合形狀與裝置條件。
            self.validate_fusion_shapes(
                feature_rgb_vgg16,
                feature_rgb_googlenet,
                feature_gradient_vgg16,
            )

            # 將驗證通過的三路特徵送入特徵融合模型進行融合運算。
            fused_feature = (
                self.feature_fusion_model(
                    # 傳入第一流特徵張量。
                    feature_rgb_vgg16=(
                        feature_rgb_vgg16
                    ),
                    # 傳入第二流特徵張量。
                    feature_rgb_googlenet=(
                        feature_rgb_googlenet
                    ),
                    # 傳入第三流特徵張量。
                    feature_gradient_vgg16=(
                        feature_gradient_vgg16
                    ),
                )
            )

        # 印出第一流輸出特徵的張量形狀。
        print(
            "第一流 shape：",
            tuple(feature_rgb_vgg16.shape),
        )

        # 印出第二流輸出特徵的張量形狀。
        print(
            "第二流 shape：",
            tuple(feature_rgb_googlenet.shape),
        )

        # 印出第三流輸出特徵的張量形狀。
        print(
            "第三流 shape：",
            tuple(feature_gradient_vgg16.shape),
        )

        # 印出融合後最終特徵的張量形狀。
        print(
            "融合後 shape：",
            tuple(fused_feature.shape),
        )

        # 回傳包含三流個別特徵與融合後特徵的字典。
        return {
            # 存入第一流彩色 VGG16 特徵。
            "rgb_vgg16": feature_rgb_vgg16,
            # 存入第二流彩色 GoogLeNet 特徵。
            "rgb_googlenet": (
                feature_rgb_googlenet
            ),
            # 存入第三流梯度 VGG16 特徵。
            "gradient_vgg16": (
                feature_gradient_vgg16
            ),
            # 存入最終融合特徵張量。
            "fused_feature": fused_feature,
        }

    # 定義將單通道二維特徵圖線性正規化至 0 到 1 區間的靜態方法。
    @staticmethod
    def normalize_graymap(feature_map):
        # 計算特徵圖陣列中的最小數值並轉為浮點數。
        feature_min = float(
            feature_map.min()
        )
        # 計算特徵圖陣列中的最大數值並轉為浮點數。
        feature_max = float(
            feature_map.max()
        )

        # 若最大與最小值差距小於極小值門檻則回傳全零陣列以避免除以零。
        if feature_max - feature_min < 1e-8:
            # 回傳形狀相同且資料型別為 float32 的全零陣列。
            return np.zeros_like(
                feature_map,
                dtype=np.float32,
            )

        # 執行最小最大正規化將所有特徵值線性映射至 0 到 1 之間。
        return (
            # 每個元素減去最小值。
            feature_map - feature_min
        ) / (
            # 除以全距範圍以完成正規化。
            feature_max - feature_min
        )

    # 定義將正規化後的灰階陣列存成實體圖片檔案的靜態方法。
    @staticmethod
    def save_graymap(
        # 接收數值介於 0 到 1 的二維正規化灰階陣列。
        graymap,
        # 接收目標圖片檔案的儲存路徑。
        save_path,
    ):
        # 將儲存路徑轉換為 Path 物件。
        save_path = Path(save_path)

        # 遞迴建立儲存路徑所需的父目錄若已存在則忽略。
        save_path.parent.mkdir(
            # 允許同時建立多層不存在的父目錄。
            parents=True,
            # 若目標目錄已存在則不拋出例外。
            exist_ok=True,
        )

        # 將 0 到 1 的浮點數縮放至 0 到 255 並轉換為 8 位元無號整數。
        gray_uint8 = (
            # 將正規化數值乘以 255 還原灰階強度。
            graymap * 255
        ).clip(
            # 將數值下限裁切限制在 0。
            0,
            # 將數值上限裁切限制在 255。
            255,
        ).astype(
            # 轉換為無號 8 位元整數像素格式。
            np.uint8
        )

        # 建立單通道灰階模式的 PIL 影像物件並儲存至指定路徑。
        Image.fromarray(
            # 傳入轉換完成的 8 位元灰階像素陣列。
            gray_uint8,
            # 指定影像色彩模式為單通道灰階 L。
            mode="L",
        ).save(
            # 指定輸出圖片檔案路徑。
            save_path
        )

    # 定義從四維特徵張量中篩選指定通道並匯出灰階特徵圖的方法。
    def save_selected_feature_graymaps(
        self,
        # 接收四維特徵張量。
        feature,
        # 接收特徵圖輸出的目標資料夾路徑。
        save_dir,
        # 接收原始圖片的主檔名用於命名輸出圖檔。
        image_stem,
        # 接收欲匯出的通道索引清單預設為 None。
        channel_indices=None,
    ):
        # 將儲存資料夾路徑轉換為 Path 物件。
        save_dir = Path(save_dir)

        # 確保目標儲存資料夾存在若不存在則自動建立。
        save_dir.mkdir(
            # 允許建立多層父目錄。
            parents=True,
            # 目錄已存在時不產生錯誤。
            exist_ok=True,
        )

        # 檢查輸入的特徵張量是否為四維結構。
        if feature.ndim != 4:
            # 若非四維張量則拋出數值錯誤。
            raise ValueError(
                "feature 必須為 [B, C, H, W]，"
                f"目前為：{tuple(feature.shape)}"
            )

        # 分離計算圖並搬移至 CPU 轉為 NumPy 陣列後取出第一筆批次資料。
        feature_np = (
            feature.detach()
            .cpu()
            .numpy()[0]
        )

        # 取得該特徵張量的總通道數量。
        total_channels = (
            feature_np.shape[0]
        )

        # 若未指定欲匯出的通道索引清單則預設選取前五個通道。
        if channel_indices is None:
            # 設定預設通道索引為 0 到 4。
            channel_indices = [
                0,
                1,
                2,
                3,
                4,
            ]

        # 初始化記錄已成功儲存檔案路徑的清單。
        saved_paths = []

        # 依序走訪清單中指定的每一個通道索引。
        for channel_idx in channel_indices:
            # 檢查目前通道索引是否落在合法的通道數量範圍內。
            if not 0 <= channel_idx < total_channels:
                # 若索引超出範圍則印出提示訊息並略過該通道。
                print(
                    f"略過不存在的 channel："
                    f"{channel_idx}"
                )
                continue

            # 從三維特徵陣列中取出指定通道的二維空間特徵圖。
            single_feature_map = (
                feature_np[channel_idx]
            )

            # 將取出的單通道特徵圖正規化至 0 到 1 之間。
            graymap = self.normalize_graymap(
                single_feature_map
            )

            # 組合包含原始檔名與三位數補零通道編號的輸出檔案路徑。
            save_path = (
                save_dir
                / (
                    f"{image_stem}_channel_"
                    f"{channel_idx:03d}_graymap.png"
                )
            )

            # 呼叫靜態存檔方法將正規化灰階圖寫入磁碟。
            self.save_graymap(
                graymap,
                save_path,
            )

            # 將成功寫入的檔案路徑字串加入回傳清單中。
            saved_paths.append(
                str(save_path)
            )

        # 回傳所有已儲存灰階特徵圖的路徑字串清單。
        return saved_paths

    # 定義計算特徵張量各項數值分布統計指標的靜態方法。
    @staticmethod
    def calculate_feature_metrics(
        # 接收待統計的特徵張量。
        feature,
    ):
        # 將特徵張量從計算圖分離並搬移至 CPU 轉換為 NumPy 陣列。
        feature_np = (
            feature.detach()
            .cpu()
            .numpy()
        )

        # 計算並回傳包含形狀、均值、標準差、極值、範數與非零比例的字典。
        return {
            # 記錄特徵張量的維度形狀字串。
            "feature_shape": str(
                tuple(feature_np.shape)
            ),
            # 計算所有特徵元素的算術平均值。
            "feature_mean": float(
                np.mean(feature_np)
            ),
            # 計算所有特徵元素的標準差。
            "feature_std": float(
                np.std(feature_np)
            ),
            # 取得所有特徵元素中的最小值。
            "feature_min": float(
                np.min(feature_np)
            ),
            # 取得所有特徵元素中的最大值。
            "feature_max": float(
                np.max(feature_np)
            ),
            # 計算所有特徵元素絕對值總和的 L1 範數。
            "feature_l1": float(
                np.sum(np.abs(feature_np))
            ),
            # 計算所有特徵元素平方和開根號的 L2 範數。
            "feature_l2": float(
                np.sqrt(
                    np.sum(feature_np ** 2)
                )
            ),
            # 計算非零元素個數佔總元素個數的比例。
            "nonzero_ratio": float(
                np.count_nonzero(feature_np)
                / feature_np.size
            ),
        }

    # 定義遞迴搜尋指定資料夾內所有支援格式影像檔案路徑的方法。
    def find_image_paths(
        self,
        # 接收待搜尋的影像根資料夾路徑。
        image_folder,
    ):
        # 將輸入的資料夾路徑轉換為 Path 物件。
        image_folder = Path(
            image_folder
        )

        # 檢查輸入的影像資料夾路徑是否存在。
        if not image_folder.exists():
            # 若路徑不存在則拋出找不到檔案錯誤。
            raise FileNotFoundError(
                f"找不到圖片資料夾："
                f"{image_folder}"
            )

        # 檢查輸入的路徑是否確實為目錄而非一般檔案。
        if not image_folder.is_dir():
            # 若非目錄則拋出非目錄錯誤。
            raise NotADirectoryError(
                f"輸入路徑不是資料夾："
                f"{image_folder}"
            )

        # 遞迴走訪資料夾下所有項目篩選出支援的圖檔並依路徑名稱排序。
        image_paths = sorted(
            path
            for path in image_folder.rglob("*")
            if (
                # 確認該項目為一般實體檔案。
                path.is_file()
                # 確認小寫副檔名包含在支援的影像格式集合中。
                and path.suffix.lower()
                in self.IMAGE_EXTENSIONS
            )
        )

        # 若資料夾內未找到任何符合格式的影像檔案則拋出找不到檔案錯誤。
        if not image_paths:
            raise FileNotFoundError(
                f"資料夾內找不到圖片："
                f"{image_folder}"
            )

        # 回傳已排序的影像檔案 Path 物件清單。
        return image_paths

    # 定義依指定特徵流批次處理資料夾內所有影像並匯出報表與特徵圖的內部方法。
    def _extract_stream_folder(
        self,
        # 接收來源影像資料夾路徑。
        image_folder,
        # 接收輸出結果根資料夾路徑。
        output_dir,
        # 接收特徵流的程式內部識別鍵名。
        stream_key,
        # 接收特徵流的中文顯示名稱。
        stream_name,
        # 接收所使用的模型架構名稱字串。
        model_name,
        # 接收執行特徵擷取的可呼叫函式或方法。
        feature_extractor,
        # 接收欲匯出灰階圖的通道索引清單預設為 None。
        channel_indices=None,
    ):
        # 將輸出目錄路徑轉換為 Path 物件。
        output_dir = Path(
            output_dir
        )

        # 設定灰階特徵圖的輸出子資料夾路徑。
        feature_map_dir = (
            output_dir / "graymaps"
        )

        # 建立灰階特徵圖輸出子資料夾若已存在則略過。
        feature_map_dir.mkdir(
            # 允許建立多層父目錄。
            parents=True,
            # 目錄已存在時不拋出例外。
            exist_ok=True,
        )

        # 搜尋並取得來源資料夾中所有支援格式的影像檔案路徑清單。
        image_paths = self.find_image_paths(
            image_folder
        )

        # 初始化存放每張影像統計指標與元資料的結果清單。
        results = []
        # 初始化記錄最後處理影像特徵維度形狀的變數。
        last_feature_shape = None

        # 依序走訪每一張待處理的影像並從 1 開始計數。
        for image_number, image_path in enumerate(
            image_paths,
            start=1,
        ):
            # 在終端機印出目前特徵流的處理進度與檔案名稱。
            print(
                f"[{stream_name}] "
                f"{image_number}/{len(image_paths)} "
                f"處理：{image_path.name}"
            )

            # 記錄單張影像整體處理流程的開始時間戳記。
            total_start = (
                time.perf_counter()
            )

            # 記錄影像讀取與張量前處理的開始時間戳記。
            preprocess_start = (
                time.perf_counter()
            )

            # 讀取影像檔案並轉換為標準化的四維批次張量。
            input_tensor = (
                self.load_image_as_tensor(
                    image_path
                )
            )

            # 計算影像前處理步驟所耗費的秒數。
            preprocess_time = (
                time.perf_counter()
                - preprocess_start
            )

            # 記錄模型前向推論的開始時間戳記。
            inference_start = (
                time.perf_counter()
            )

            # 呼叫傳入的特徵擷取器計算該影像的特徵張量。
            feature = feature_extractor(
                input_tensor
            )

            # 若在 CUDA 裝置上執行則呼叫同步函式以確保精確量測 GPU 運算時間。
            if str(self.device).startswith(
                "cuda"
            ):
                # 等待所有已排程的 CUDA 核心運算完成。
                torch.cuda.synchronize()

            # 計算模型推論步驟所耗費的秒數。
            inference_time = (
                time.perf_counter()
                - inference_start
            )

            # 更新記錄目前特徵張量的維度形狀元組。
            last_feature_shape = tuple(
                feature.shape
            )

            # 記錄儲存灰階特徵圖的開始時間戳記。
            save_start = (
                time.perf_counter()
            )

            # 匯出指定通道的灰階特徵圖並取得所有存檔路徑清單。
            saved_graymaps = (
                self.save_selected_feature_graymaps(
                    # 傳入擷取出的四維特徵張量。
                    feature=feature,
                    # 傳入灰階圖輸出子目錄路徑。
                    save_dir=feature_map_dir,
                    # 傳入不含副檔名的原始圖片名稱。
                    image_stem=image_path.stem,
                    # 傳入指定的通道索引清單。
                    channel_indices=channel_indices,
                )
            )

            # 計算儲存灰階特徵圖所耗費的秒數。
            save_time = (
                time.perf_counter()
                - save_start
            )

            # 記錄計算特徵數值統計指標的開始時間戳記。
            metrics_start = (
                time.perf_counter()
            )

            # 計算目前特徵張量的各項數值分布統計數據。
            metrics = (
                self.calculate_feature_metrics(
                    feature
                )
            )

            # 計算統計指標運算所耗費的秒數。
            metrics_time = (
                time.perf_counter()
                - metrics_start
            )

            # 計算整張影像從讀取到統計完成所耗費的總秒數。
            total_time = (
                time.perf_counter()
                - total_start
            )

            # 將影像路徑、模型資訊、存檔紀錄與各階段耗時更新至指標字典中。
            metrics.update({
                # 記錄原始影像檔案名稱。
                "image_name": image_path.name,
                # 記錄原始影像完整路徑字串。
                "image_path": str(image_path),
                # 記錄特徵流識別鍵名。
                "stream_key": stream_key,
                # 記錄特徵流顯示名稱。
                "stream_name": stream_name,
                # 記錄使用的模型名稱。
                "model_name": model_name,
                # 記錄成功匯出的灰階特徵圖張數。
                "saved_graymap_count": len(
                    saved_graymaps
                ),
                # 使用直線符號串接所有匯出的灰階圖檔案路徑。
                "saved_graymap_paths": " | ".join(
                    saved_graymaps
                ),
                # 記錄四捨五入至小數點後六位的前處理耗時秒數。
                "preprocess_time_sec": round(
                    preprocess_time,
                    6,
                ),
                # 記錄四捨五入至小數點後六位的推論耗時秒數。
                "inference_time_sec": round(
                    inference_time,
                    6,
                ),
                # 記錄四捨五入至小數點後六位的特徵圖存檔耗時秒數。
                "graymap_save_time_sec": round(
                    save_time,
                    6,
                ),
                # 記錄四捨五入至小數點後六位的指標計算耗時秒數。
                "metrics_time_sec": round(
                    metrics_time,
                    6,
                ),
                # 記錄四捨五入至小數點後六位的總處理耗時秒數。
                "total_time_sec": round(
                    total_time,
                    6,
                ),
            })

            # 將本張影像的完整統計紀錄加入總結果清單中。
            results.append(metrics)

            # 刪除輸入影像張量變數以立即釋放參考計數。
            del input_tensor
            # 刪除輸出特徵張量變數以立即釋放參考計數。
            del feature

            # 若目前使用 CUDA 運算裝置則清理未使用的 GPU 快取記憶體。
            if str(self.device).startswith(
                "cuda"
            ):
                # 釋放 PyTorch 快取分配器中的閒置顯示記憶體。
                torch.cuda.empty_cache()

        # 組合統計報表 CSV 檔案的完整輸出路徑。
        csv_path = (
            output_dir
            / f"{stream_key}_feature_metrics.csv"
        )

        # 定義輸出 CSV 報表的欄位標題順序清單。
        fieldnames = [
            # 影像檔名欄位。
            "image_name",
            # 影像路徑欄位。
            "image_path",
            # 特徵流鍵名欄位。
            "stream_key",
            # 特徵流名稱欄位。
            "stream_name",
            # 模型名稱欄位。
            "model_name",
            # 特徵形狀欄位。
            "feature_shape",
            # 特徵平均值欄位。
            "feature_mean",
            # 特徵標準差欄位。
            "feature_std",
            # 特徵最小值欄位。
            "feature_min",
            # 特徵最大值欄位。
            "feature_max",
            # 特徵 L1 範數欄位。
            "feature_l1",
            # 特徵 L2 範數欄位。
            "feature_l2",
            # 非零元素比例欄位。
            "nonzero_ratio",
            # 儲存灰階圖數量欄位。
            "saved_graymap_count",
            # 儲存灰階圖路徑清單欄位。
            "saved_graymap_paths",
            # 前處理耗時欄位。
            "preprocess_time_sec",
            # 推論耗時欄位。
            "inference_time_sec",
            # 灰階圖存檔耗時欄位。
            "graymap_save_time_sec",
            # 統計計算耗時欄位。
            "metrics_time_sec",
            # 總處理耗時欄位。
            "total_time_sec",
        ]

        # 以 UTF-8 BOM 編碼開啟 CSV 檔案進行寫入以確保 Excel 正確顯示中文。
        with open(
            # 指定輸出 CSV 檔案路徑。
            csv_path,
            # 設定檔案開啟模式為覆寫模式。
            "w",
            # 設定空換行字元以避免在 Windows 產生多餘空行。
            newline="",
            # 設定編碼為包含 BOM 的 utf-8-sig。
            encoding="utf-8-sig",
        ) as csv_file:
            # 建立指定欄位順序的字典寫入器實例。
            writer = csv.DictWriter(
                # 傳入已開啟的 CSV 檔案物件。
                csv_file,
                # 傳入定義好的欄位標題清單。
                fieldnames=fieldnames,
            )

            # 將欄位名稱寫入 CSV 檔案的第一列標題列。
            writer.writeheader()
            # 將所有影像的統計指標字典批次寫入 CSV 檔案。
            writer.writerows(results)

        # 回傳包含批次處理摘要資訊與所有詳細統計結果的字典。
        return {
            # 記錄本次處理的影像總張數。
            "image_count": len(
                image_paths
            ),
            # 記錄結果輸出的根目錄路徑字串。
            "output_dir": str(
                output_dir
            ),
            # 記錄灰階特徵圖的存放資料夾路徑字串。
            "graymap_dir": str(
                feature_map_dir
            ),
            # 以別名鍵記錄相同的特徵圖存放資料夾路徑字串。
            "feature_map_dir": str(
                feature_map_dir
            ),
            # 記錄產生的 CSV 統計報表檔案路徑字串。
            "csv_path": str(
                csv_path
            ),
            # 記錄最後處理影像的特徵張量維度形狀。
            "feature_shape": (
                last_feature_shape
            ),
            # 記錄特徵流識別鍵名。
            "stream_key": stream_key,
            # 記錄特徵流中文顯示名稱。
            "stream_name": stream_name,
            # 記錄使用的模型名稱。
            "model_name": model_name,
            # 記錄包含每張影像詳細數據的結果清單。
            "results": results,
        }

    # 定義批次擷取資料夾內所有影像第一流特徵的公開方法。
    def extract_first_stream_folder(
        self,
        # 接收來源影像資料夾路徑。
        image_folder,
        # 接收輸出結果根資料夾路徑。
        output_dir,
        # 接收欲匯出灰階圖的通道索引清單預設為 None。
        channel_indices=None,
    ):
        # 確保第一流彩色 VGG16 模型已載入就緒。
        self.load_first_stream()

        # 呼叫通用批次處理內部方法執行第一流特徵擷取並回傳結果。
        return self._extract_stream_folder(
            # 傳入來源影像資料夾路徑。
            image_folder=image_folder,
            # 傳入輸出資料夾路徑。
            output_dir=output_dir,
            # 設定第一流的識別鍵名。
            stream_key="rgb_vgg16",
            # 設定第一流的中文顯示名稱。
            stream_name="第一流 RGB + VGG16",
            # 設定第一流的模型架構名稱。
            model_name=(
                "RGB + VGG16-like conv5_3"
            ),
            # 傳入第一流的單張特徵擷取方法。
            feature_extractor=(
                self.extract_first_stream_feature
            ),
            # 傳入指定的通道索引清單。
            channel_indices=channel_indices,
        )

    # 定義批次擷取資料夾內所有影像第二流特徵的公開方法。
    def extract_second_stream_folder(
        self,
        # 接收來源影像資料夾路徑。
        image_folder,
        # 接收輸出結果根資料夾路徑。
        output_dir,
        # 接收欲匯出灰階圖的通道索引清單預設為 None。
        channel_indices=None,
    ):
        # 確保第二流彩色 GoogLeNet 模型已載入就緒。
        self.load_second_stream()

        # 呼叫通用批次處理內部方法執行第二流特徵擷取並回傳結果。
        return self._extract_stream_folder(
            # 傳入來源影像資料夾路徑。
            image_folder=image_folder,
            # 傳入輸出資料夾路徑。
            output_dir=output_dir,
            # 設定第二流的識別鍵名。
            stream_key="rgb_googlenet",
            # 設定第二流的中文顯示名稱。
            stream_name=(
                "第二流 RGB + GoogLeNet"
            ),
            # 設定第二流的模型架構名稱。
            model_name=(
                "RGB + GoogLeNet Inception 4c"
            ),
            # 傳入第二流的單張特徵擷取方法。
            feature_extractor=(
                self.extract_second_stream_feature
            ),
            # 傳入指定的通道索引清單。
            channel_indices=channel_indices,
        )

    # 定義批次擷取資料夾內所有影像第三流特徵的公開方法。
    def extract_third_stream_folder(
        self,
        # 接收來源影像資料夾路徑。
        image_folder,
        # 接收輸出結果根資料夾路徑。
        output_dir,
        # 接收欲匯出灰階圖的通道索引清單預設為 None。
        channel_indices=None,
    ):
        # 確保第三流梯度 VGG16 模型已載入就緒。
        self.load_third_stream()

        # 呼叫通用批次處理內部方法執行第三流特徵擷取並回傳結果。
        return self._extract_stream_folder(
            # 傳入來源影像資料夾路徑。
            image_folder=image_folder,
            # 傳入輸出資料夾路徑。
            output_dir=output_dir,
            # 設定第三流的識別鍵名。
            stream_key="gradient_vgg16",
            # 設定第三流的中文顯示名稱。
            stream_name=(
                "第三流 Gradient + VGG16"
            ),
            # 設定第三流的模型架構名稱。
            model_name=(
                "Gradient + VGG16-like conv5_3"
            ),
            # 傳入第三流的單張特徵擷取方法。
            feature_extractor=(
                self.extract_third_stream_feature
            ),
            # 傳入指定的通道索引清單。
            channel_indices=channel_indices,
        )

    # 定義回傳目前管理員硬體裝置、三流載入狀態與融合設定摘要的方法。
    def summary(self):
        # 回傳包含硬體裝置、三流模型狀態與小波融合參數的摘要字典。
        return {
            # 記錄目前設定的運算裝置名稱。
            "device": self.device,
            # 記錄第一流模型的載入狀態與架構名稱。
            "first_stream": {
                # 取得第一流目前的載入狀態字串。
                "status": (
                    self.first_stream_status
                ),
                # 記錄第一流的模型名稱。
                "model_name": (
                    "RGB + VGG16-like conv5_3"
                ),
            },
            # 記錄第二流模型的載入狀態與架構名稱。
            "second_stream": {
                # 取得第二流目前的載入狀態字串。
                "status": (
                    self.second_stream_status
                ),
                # 記錄第二流的模型名稱。
                "model_name": (
                    "RGB + GoogLeNet Inception 4c"
                ),
            },
            # 記錄第三流模型的載入狀態與架構名稱。
            "third_stream": {
                # 取得第三流目前的載入狀態字串。
                "status": (
                    self.third_stream_status
                ),
                # 記錄第三流的模型名稱。
                "model_name": (
                    "Gradient + VGG16-like conv5_3"
                ),
            },
            # 記錄特徵融合模型的演算法與小波設定參數。
            "feature_fusion": {
                # 取得融合方法列舉的字串值。
                "method": (
                    self.feature_fusion_model
                    .method
                    .value
                ),
                # 取得小波基底函數名稱。
                "wavelet": (
                    self.feature_fusion_model.wavelet
                ),
                # 取得小波分解層數設定值。
                "wavelet_level": (
                    self.feature_fusion_model
                    .wavelet_level
                ),
            },
        }