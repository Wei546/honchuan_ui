# 啟用延遲型別註解，讓 Python 3.9 也能使用 X | Y 語法。
from __future__ import annotations

# 匯入列舉型別，用於定義可選的融合方法。
from enum import Enum

# 匯入序列型別註解，用於標註小波係數容器。
from typing import Sequence

# 匯入 NumPy，小波融合階段以 CPU 陣列運算。
import numpy as np

# 匯入 PyWavelets，提供二維小波分解與重建。
import pywt

# 匯入 PyTorch 主模組。
import torch

# 匯入 Tensor 型別，用於型別註解。
from torch import Tensor

# 匯入神經網路模組，用於繼承 nn.Module。
import torch.nn as nn


# 支援的特徵融合方法列舉。
class FusionMethod(str, Enum):

    # 逐位置相加融合。
    SUM = "sum"

    # 逐位置平均融合。
    MEAN = "mean"

    # 逐位置取最大值融合。
    MAXIMUM = "maximum"

    # 小波轉換融合。
    WAVELET = "wavelet"


# 三流 CNN 特徵融合模型。
# 三流輸入格式均為 PyTorch NCHW: [Batch, Channel, Height, Width]。
# 目前的特徵尺寸為 [B, 512, 128, 153]。
# 三個輸入分別為:
# feature_rgb_vgg16: RGB 影像經 VGG16 conv5_3 擷取的特徵。
# feature_rgb_googlenet: RGB 影像經 GoogLeNet inception_4c 擷取的特徵。
# feature_gradient_vgg16: Gradient 影像經 VGG16 conv5_3 擷取的特徵。
# 支援 Sum、Mean、Maximum、Wavelet 四種融合方式。
# Wavelet Fusion 依論文採兩階段: 先融合兩路 RGB 特徵，再與 Gradient 特徵融合。
# 注意: PyWavelets 使用 NumPy/CPU 運算，因此 wavelet 模式不保留 autograd 計算圖。
# 注意: wavelet 模式不適合作為需要反向傳播的可訓練層，適合離線特徵融合。
# 注意: 融合完成後仍會轉回原本 Tensor 的 device 與 dtype。
class FeatureFusionModel(nn.Module):

    # 初始化融合方法與小波參數。
    def __init__(
        self,
        method: FusionMethod | str = FusionMethod.WAVELET,
        wavelet: str = "db1",
        wavelet_level: int = 5,
        wavelet_mode: str = "symmetric",
    ) -> None:

        # 呼叫父類別建構子。
        super().__init__()

        # 將字串或列舉轉為 FusionMethod，不合法則拋出錯誤。
        try:
            self.method = FusionMethod(method)
        except ValueError as error:
            valid_methods = [item.value for item in FusionMethod]

            raise ValueError(
                f"不支援的融合方法:{method}。"
                f"可用方法為:{valid_methods}"
            ) from error

        # 檢查分解層數至少為一層。
        if wavelet_level < 1:
            raise ValueError(
                f"wavelet_level 必須大於或等於 1,"
                f"目前為 {wavelet_level}。"
            )

        # 檢查 PyWavelets 是否支援指定的小波基底。
        try:
            pywt.Wavelet(wavelet)
        except ValueError as error:
            raise ValueError(
                f"PyWavelets 不支援小波:{wavelet}"
            ) from error

        # 保存小波基底名稱。
        self.wavelet = wavelet

        # 保存期望的分解層數。
        self.wavelet_level = wavelet_level

        # 保存邊界延拓模式。
        self.wavelet_mode = wavelet_mode

    # 執行三流特徵融合。
    # 三個輸入 shape 均為 [B, C, H, W]，回傳 shape 同樣為 [B, C, H, W]。
    def forward(
        self,
        feature_rgb_vgg16: Tensor,
        feature_rgb_googlenet: Tensor,
        feature_gradient_vgg16: Tensor,
    ) -> Tensor:

        # 先驗證三流輸入是否可以逐位置融合。
        self._validate_features(
            feature_rgb_vgg16,
            feature_rgb_googlenet,
            feature_gradient_vgg16,
        )

        # Sum Fusion 分支。
        if self.method == FusionMethod.SUM:
            return self._sum_fusion(
                feature_rgb_vgg16,
                feature_rgb_googlenet,
                feature_gradient_vgg16,
            )

        # Mean Fusion 分支。
        if self.method == FusionMethod.MEAN:
            return self._mean_fusion(
                feature_rgb_vgg16,
                feature_rgb_googlenet,
                feature_gradient_vgg16,
            )

        # Maximum Fusion 分支。
        if self.method == FusionMethod.MAXIMUM:
            return self._maximum_fusion(
                feature_rgb_vgg16,
                feature_rgb_googlenet,
                feature_gradient_vgg16,
            )

        # Wavelet Fusion 分支。
        if self.method == FusionMethod.WAVELET:
            return self._three_stream_wavelet_fusion(
                feature_rgb_vgg16,
                feature_rgb_googlenet,
                feature_gradient_vgg16,
            )

        # 理論上不會執行到此處，作為防呆。
        raise RuntimeError(
            f"尚未實作融合方法:{self.method}"
        )

    # 驗證三流 Tensor 是否可以進行逐位置融合。
    @staticmethod
    def _validate_features(
        *features: Tensor,
    ) -> None:

        # 檢查輸入數量必須為三個。
        if len(features) != 3:
            raise ValueError(
                f"特徵融合需要三個輸入,目前收到 {len(features)} 個。"
            )

        # 以第一流作為比對基準。
        reference = features[0]

        # 檢查基準輸入型別。
        if not isinstance(reference, Tensor):
            raise TypeError(
                "輸入特徵必須是 torch.Tensor。"
            )

        # 檢查基準輸入維度必須為四維 NCHW。
        if reference.ndim != 4:
            raise ValueError(
                "輸入特徵必須是四維 NCHW Tensor,"
                f"目前 shape={tuple(reference.shape)}。"
            )

        # 逐一檢查每一流的型別、維度、shape、device、dtype 與數值。
        for index, feature in enumerate(features, start=1):

            # 檢查型別。
            if not isinstance(feature, Tensor):
                raise TypeError(
                    f"第 {index} 流不是 torch.Tensor。"
                )

            # 檢查維度。
            if feature.ndim != 4:
                raise ValueError(
                    f"第 {index} 流必須為四維 NCHW Tensor,"
                    f"目前 shape={tuple(feature.shape)}。"
                )

            # 檢查 shape 是否一致。
            if feature.shape != reference.shape:
                raise ValueError(
                    "三流特徵 shape 必須完全一致。\n"
                    f"第一流:{tuple(features[0].shape)}\n"
                    f"第二流:{tuple(features[1].shape)}\n"
                    f"第三流:{tuple(features[2].shape)}"
                )

            # 檢查 device 是否一致。
            if feature.device != reference.device:
                raise ValueError(
                    "三流特徵必須位於相同 device。\n"
                    f"第一流:{features[0].device}\n"
                    f"第 {index} 流:{feature.device}"
                )

            # 檢查 dtype 是否一致。
            if feature.dtype != reference.dtype:
                raise ValueError(
                    "三流特徵必須具有相同 dtype。\n"
                    f"第一流:{features[0].dtype}\n"
                    f"第 {index} 流:{feature.dtype}"
                )

            # 檢查是否含有 NaN 或 Inf。
            if not torch.isfinite(feature).all():
                raise ValueError(
                    f"第 {index} 流包含 NaN 或 Inf。"
                )

    # Sum Fusion。
    # 論文公式: fused = feature_a + feature_b + feature_c
    @staticmethod
    def _sum_fusion(
        feature_a: Tensor,
        feature_b: Tensor,
        feature_c: Tensor,
    ) -> Tensor:

        # 三流逐位置相加。
        return feature_a + feature_b + feature_c

    # Mean Fusion。
    # 論文公式: fused = (feature_a + feature_b + feature_c) / 3
    @staticmethod
    def _mean_fusion(
        feature_a: Tensor,
        feature_b: Tensor,
        feature_c: Tensor,
    ) -> Tensor:

        # 在新維度堆疊三流特徵。
        stacked_features = torch.stack(
            [feature_a, feature_b, feature_c],
            dim=0,
        )

        # 沿堆疊維度取平均。
        return torch.mean(
            stacked_features,
            dim=0,
        )

    # Maximum Fusion。
    # 論文公式: fused(i, j) = max(feature_a(i, j), feature_b(i, j), feature_c(i, j))
    @staticmethod
    def _maximum_fusion(
        feature_a: Tensor,
        feature_b: Tensor,
        feature_c: Tensor,
    ) -> Tensor:

        # 在新維度堆疊三流特徵。
        stacked_features = torch.stack(
            [feature_a, feature_b, feature_c],
            dim=0,
        )

        # 沿堆疊維度取最大值。
        return torch.amax(
            stacked_features,
            dim=0,
        )

    # 依論文執行兩階段 Wavelet Fusion。
    # Stage 1: RGB-VGG16 + RGB-GoogLeNet。
    # Stage 2: Stage 1 結果 + Gradient-VGG16。
    # 回傳 shape 與輸入相同。
    def _three_stream_wavelet_fusion(
        self,
        feature_rgb_vgg16: Tensor,
        feature_rgb_googlenet: Tensor,
        feature_gradient_vgg16: Tensor,
    ) -> Tensor:

        # 記錄原始 device，融合後需轉回。
        original_device = feature_rgb_vgg16.device

        # 記錄原始 dtype，融合後需轉回。
        original_dtype = feature_rgb_vgg16.dtype

        # 記錄原始 shape，最後用於驗證輸出尺寸。
        original_shape = feature_rgb_vgg16.shape

        # Wavelet fusion 是離線非微分運算，第一流轉為 CPU float32 NumPy 陣列。
        feature_a = (
            feature_rgb_vgg16
            .detach()
            .to(dtype=torch.float32)
            .cpu()
            .numpy()
        )

        # 第二流轉為 CPU float32 NumPy 陣列。
        feature_b = (
            feature_rgb_googlenet
            .detach()
            .to(dtype=torch.float32)
            .cpu()
            .numpy()
        )

        # 第三流轉為 CPU float32 NumPy 陣列。
        feature_c = (
            feature_gradient_vgg16
            .detach()
            .to(dtype=torch.float32)
            .cpu()
            .numpy()
        )

        # 取出批次大小、通道數與空間尺寸。
        batch_size, channels, height, width = feature_a.shape

        # 預先配置融合結果的輸出陣列。
        fused_result = np.empty(
            shape=(
                batch_size,
                channels,
                height,
                width,
            ),
            dtype=np.float32,
        )

        # 逐一走訪每個 batch。
        for batch_index in range(batch_size):

            # 逐一走訪每個 channel。
            for channel_index in range(channels):

                # 取出目前通道的 RGB-VGG16 feature map。
                rgb_vgg_map = feature_a[
                    batch_index,
                    channel_index,
                ]

                # 取出目前通道的 RGB-GoogLeNet feature map。
                rgb_googlenet_map = feature_b[
                    batch_index,
                    channel_index,
                ]

                # 取出目前通道的 Gradient-VGG16 feature map。
                gradient_vgg_map = feature_c[
                    batch_index,
                    channel_index,
                ]

                # 第一階段: RGB-VGG16 與 RGB-GoogLeNet 融合。
                first_stage_fusion = self._wavelet_fuse_pair(
                    rgb_vgg_map,
                    rgb_googlenet_map,
                )

                # 第二階段: 前一階段結果與 Gradient-VGG16 融合。
                final_stage_fusion = self._wavelet_fuse_pair(
                    first_stage_fusion,
                    gradient_vgg_map,
                )

                # 因為 width=153 為奇數，小波重建後可能多一列或多一行，故裁切回原始 H、W。
                fused_result[
                    batch_index,
                    channel_index,
                ] = self._restore_spatial_shape(
                    final_stage_fusion,
                    target_height=height,
                    target_width=width,
                )

        # 將 NumPy 結果轉回原本的 device 與 dtype。
        fused_tensor = torch.from_numpy(
            fused_result
        ).to(
            device=original_device,
            dtype=original_dtype,
        )

        # 驗證輸出尺寸是否與輸入一致。
        if fused_tensor.shape != original_shape:
            raise RuntimeError(
                "Wavelet Fusion 輸出尺寸異常。\n"
                f"預期:{tuple(original_shape)}\n"
                f"實際:{tuple(fused_tensor.shape)}"
            )

        # 回傳融合後的 Tensor。
        return fused_tensor

    # 對兩張二維 feature map 執行小波融合。
    # 論文規則: 低頻 approximation 採 maximum approximation fusion rule。
    # 論文規則: 高頻 detail 採 minimum detail fusion rule。
    # pywt.wavedec2 的輸出為 [cA_n, (cH_n, cV_n, cD_n), ..., (cH_1, cV_1, cD_1)]。
    def _wavelet_fuse_pair(
        self,
        feature_map_a: np.ndarray,
        feature_map_b: np.ndarray,
    ) -> np.ndarray:

        # 檢查第一張 feature map 必須為二維。
        if feature_map_a.ndim != 2:
            raise ValueError(
                "feature_map_a 必須是二維陣列,"
                f"目前 shape={feature_map_a.shape}。"
            )

        # 檢查第二張 feature map 必須為二維。
        if feature_map_b.ndim != 2:
            raise ValueError(
                "feature_map_b 必須是二維陣列,"
                f"目前 shape={feature_map_b.shape}。"
            )

        # 若兩張 feature map 尺寸不同，先對齊到共同尺寸。
        if feature_map_a.shape != feature_map_b.shape:
            target_height = min(
                feature_map_a.shape[0],
                feature_map_b.shape[0],
            )
            target_width = min(
                feature_map_a.shape[1],
                feature_map_b.shape[1],
            )

            feature_map_a = self._restore_spatial_shape(
                feature_map_a,
                target_height=target_height,
                target_width=target_width,
            )
            feature_map_b = self._restore_spatial_shape(
                feature_map_b,
                target_height=target_height,
                target_width=target_width,
            )

        # 依影像尺寸取得合法的分解層數。
        actual_level = self._get_valid_wavelet_level(
            height=feature_map_a.shape[0],
            width=feature_map_a.shape[1],
        )

        # 對第一張 feature map 執行二維小波分解。
        coefficients_a = pywt.wavedec2(
            data=feature_map_a,
            wavelet=self.wavelet,
            mode=self.wavelet_mode,
            level=actual_level,
        )

        # 對第二張 feature map 執行二維小波分解。
        coefficients_b = pywt.wavedec2(
            data=feature_map_b,
            wavelet=self.wavelet,
            mode=self.wavelet_mode,
            level=actual_level,
        )

        # 依融合規則合併兩組小波係數。
        fused_coefficients = self._fuse_wavelet_coefficients(
            coefficients_a,
            coefficients_b,
        )

        # 以融合後的係數執行小波逆轉換。
        reconstructed = pywt.waverec2(
            coeffs=fused_coefficients,
            wavelet=self.wavelet,
            mode=self.wavelet_mode,
        )

        # 統一轉為 float32 後回傳。
        return reconstructed.astype(
            np.float32,
            copy=False,
        )

    # 融合兩組 wavedec2 係數。
    # coefficients[0] 為最深層低頻 approximation coefficient。
    # coefficients[1:] 為各層高頻 detail coefficients: (horizontal, vertical, diagonal)。
    @staticmethod
    def _fuse_wavelet_coefficients(
        coefficients_a: Sequence,
        coefficients_b: Sequence,
    ) -> list:

        # 檢查兩組係數層數是否一致。
        if len(coefficients_a) != len(coefficients_b):
            raise ValueError(
                "兩組小波係數層數不一致。"
            )

        # 低頻: maximum approximation fusion rule。
        fused_approximation = np.maximum(
            coefficients_a[0],
            coefficients_b[0],
        )

        # 以低頻係數作為融合結果的第一項。
        fused_coefficients: list = [
            fused_approximation
        ]

        # 高頻: minimum detail fusion rule，逐層處理。
        for detail_a, detail_b in zip(
            coefficients_a[1:],
            coefficients_b[1:],
        ):

            # 檢查高頻係數是否包含三個方向分量。
            if len(detail_a) != 3 or len(detail_b) != 3:
                raise ValueError(
                    "二維小波高頻係數應包含 "
                    "horizontal、vertical、diagonal 三組。"
                )

            # 融合水平方向細節係數。
            fused_horizontal = np.minimum(
                detail_a[0],
                detail_b[0],
            )

            # 融合垂直方向細節係數。
            fused_vertical = np.minimum(
                detail_a[1],
                detail_b[1],
            )

            # 融合對角方向細節係數。
            fused_diagonal = np.minimum(
                detail_a[2],
                detail_b[2],
            )

            # 將該層融合後的三個方向係數加入結果。
            fused_coefficients.append(
                (
                    fused_horizontal,
                    fused_vertical,
                    fused_diagonal,
                )
            )

        # 回傳可直接送入 waverec2 的係數串列。
        return fused_coefficients

    # 取得不超過影像尺寸限制的有效分解層數。
    # 預設設定為五層; 若未來輸入尺寸變小，則自動降低至合法層數，避免 PyWavelets 警告。
    def _get_valid_wavelet_level(
        self,
        height: int,
        width: int,
    ) -> int:

        # 建立小波物件以取得濾波器長度。
        wavelet = pywt.Wavelet(
            self.wavelet
        )

        # 計算高度方向可分解的最大層數。
        maximum_height_level = pywt.dwt_max_level(
            data_len=height,
            filter_len=wavelet.dec_len,
        )

        # 計算寬度方向可分解的最大層數。
        maximum_width_level = pywt.dwt_max_level(
            data_len=width,
            filter_len=wavelet.dec_len,
        )

        # 取兩方向的較小值作為合法上限。
        maximum_valid_level = min(
            maximum_height_level,
            maximum_width_level,
        )

        # 若連一層都無法分解則拋出錯誤。
        if maximum_valid_level < 1:
            raise ValueError(
                "目前特徵圖尺寸過小,無法執行小波分解。\n"
                f"Height={height}, Width={width}, "
                f"Wavelet={self.wavelet}"
            )

        # 回傳設定值與合法上限的較小者。
        return min(
            self.wavelet_level,
            maximum_valid_level,
        )

    # 將小波重建結果裁切或補零至指定空間尺寸。
    # 特徵寬度 153 為奇數，因此逆小波結果可能是 154。
    @staticmethod
    def _restore_spatial_shape(
        feature_map: np.ndarray,
        target_height: int,
        target_width: int,
    ) -> np.ndarray:

        # 統一轉為 float32 陣列。
        output = np.asarray(
            feature_map,
            dtype=np.float32,
        )

        # 先裁切超出的部分。
        output = output[
            :target_height,
            :target_width,
        ]

        # 取得裁切後的實際尺寸。
        current_height, current_width = output.shape

        # 計算高度方向需要補齊的長度。
        pad_height = max(
            target_height - current_height,
            0,
        )

        # 計算寬度方向需要補齊的長度。
        pad_width = max(
            target_width - current_width,
            0,
        )

        # 若尺寸不足則以邊界值補齊。
        if pad_height > 0 or pad_width > 0:
            output = np.pad(
                output,
                pad_width=(
                    (0, pad_height),
                    (0, pad_width),
                ),
                mode="edge",
            )

        # 回傳符合目標尺寸的 feature map。
        return output


# ============================================================
# 單獨測試
# ============================================================
if __name__ == "__main__":

    # 有 GPU 則使用 GPU，否則退回 CPU。
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 定義測試用的特徵尺寸。
    expected_shape = (
        1,
        512,
        128,
        153,
    )

    # 建立 RGB-VGG16 模擬特徵。
    feature_rgb_vgg16 = torch.randn(
        expected_shape,
        device=device,
    )

    # 建立 RGB-GoogLeNet 模擬特徵。
    feature_rgb_googlenet = torch.randn(
        expected_shape,
        device=device,
    )

    # 建立 Gradient-VGG16 模擬特徵。
    feature_gradient_vgg16 = torch.randn(
        expected_shape,
        device=device,
    )

    # --------------------------------------------------------
    # 測試 Sum、Mean、Maximum
    # --------------------------------------------------------

    # 逐一測試三種逐位置融合方法。
    for method in [
        FusionMethod.SUM,
        FusionMethod.MEAN,
        FusionMethod.MAXIMUM,
    ]:

        # 建立對應方法的融合模型。
        fusion_model = FeatureFusionModel(
            method=method,
        ).to(device)

        # 以推論模式執行融合。
        with torch.inference_mode():
            fused_feature = fusion_model(
                feature_rgb_vgg16,
                feature_rgb_googlenet,
                feature_gradient_vgg16,
            )

        # 印出融合方法與輸出尺寸。
        print(
            f"{method.value:10s}: "
            f"{tuple(fused_feature.shape)}"
        )

        # 驗證輸出尺寸是否正確。
        assert tuple(
            fused_feature.shape
        ) == expected_shape

    # --------------------------------------------------------
    # Wavelet 測試
    # 512 channels 的五層兩階段小波融合耗時較久，故單元測試先使用較少通道。
    # --------------------------------------------------------

    # 定義小波測試用的較小尺寸。
    wavelet_test_shape = (
        1,
        4,
        128,
        153,
    )

    # 建立小波測試的第一流特徵。
    wavelet_feature_a = torch.randn(
        wavelet_test_shape,
        device=device,
    )

    # 建立小波測試的第二流特徵。
    wavelet_feature_b = torch.randn(
        wavelet_test_shape,
        device=device,
    )

    # 建立小波測試的第三流特徵。
    wavelet_feature_c = torch.randn(
        wavelet_test_shape,
        device=device,
    )

    # 建立 Wavelet Fusion 模型。
    wavelet_fusion_model = FeatureFusionModel(
        method=FusionMethod.WAVELET,
        wavelet="db1",
        wavelet_level=5,
    )

    # 以推論模式執行小波融合。
    with torch.inference_mode():
        wavelet_result = wavelet_fusion_model(
            wavelet_feature_a,
            wavelet_feature_b,
            wavelet_feature_c,
        )

    # 印出小波融合的輸出尺寸。
    print(
        f"{'wavelet':10s}: "
        f"{tuple(wavelet_result.shape)}"
    )

    # 驗證小波融合輸出尺寸是否正確。
    assert tuple(
        wavelet_result.shape
    ) == wavelet_test_shape

    # 全部測試通過。
    print("Feature Fusion 尺寸驗證成功。")