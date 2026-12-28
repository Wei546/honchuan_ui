# 啟用延遲型別註解以支援在 Python 3.9 中使用聯合型別語法。
from __future__ import annotations

# 從 enum 模組匯入 Enum 類別用於定義支援的融合方法列舉。
from enum import Enum

# 從 typing 模組匯入 Sequence 用於標註小波係數序列容器型別。
from typing import Sequence

# 匯入 NumPy 函式庫用於在 CPU 上執行小波變換的陣列運算。
import numpy as np

# 匯入 PyWavelets 套件用於執行二維離散小波分解與重建。
import pywt

# 匯入 PyTorch 核心函式庫用於張量操作與裝置管理。
import torch

# 從 torch 模組匯入 Tensor 類別用於型別標註。
from torch import Tensor

# 匯入 PyTorch 神經網路模組別名為 nn 以繼承模型基礎類別。
import torch.nn as nn


# 定義支援的特徵融合演算法字串列舉類別。
class FusionMethod(str, Enum):

    # 定義逐元素相加融合模式的常數值。
    SUM = "sum"

    # 定義逐元素平均融合模式的常數值。
    MEAN = "mean"

    # 定義逐元素取最大值融合模式的常數值。
    MAXIMUM = "maximum"

    # 定義二維離散小波變換融合模式的常數值。
    WAVELET = "wavelet"


# 定義將三路特徵張量透過逐元素運算或小波分解進行融合的模型類別。
class FeatureFusionModel(nn.Module):

    # 定義初始化方法並驗證融合方法與小波分解相關參數設定。
    def __init__(
        self,
        # 設定特徵融合方法預設為小波融合。
        method: FusionMethod | str = FusionMethod.WAVELET,
        # 設定小波基底函數名稱預設為 db1。
        wavelet: str = "db1",
        # 設定小波分解層數預設為 5 層。
        wavelet_level: int = 5,
        # 設定小波分解時的訊號邊界延拓模式預設為對稱延拓。
        wavelet_mode: str = "symmetric",
    ) -> None:

        # 呼叫父類別建構子完成 PyTorch 模組初始化。
        super().__init__()

        # 嘗試將傳入的融合方法參數轉換為合法的 FusionMethod 列舉成員。
        try:
            # 驗證並儲存標準化後的融合方法列舉值。
            self.method = FusionMethod(method)
        # 若傳入不支援的融合方法字串則捕捉數值錯誤並列出可用選項。
        except ValueError as error:
            # 收集所有支援的融合方法字串值建立清單。
            valid_methods = [item.value for item in FusionMethod]

            # 拋出包含錯誤原因與可用方法清單的數值錯誤。
            raise ValueError(
                # 顯示不支援的融合方法提示文字。
                f"不支援的融合方法:{method}。"
                # 附上所有合法的融合方法清單。
                f"可用方法為:{valid_methods}"
            ) from error

        # 檢查小波分解層數是否小於 1 若不合法則拋出數值錯誤。
        if wavelet_level < 1:
            # 拋出分解層數必須大於或等於一的錯誤訊息。
            raise ValueError(
                # 說明小波分解層數的最小限制條件。
                f"wavelet_level 必須大於或等於 1,"
                # 顯示目前傳入的無效層數值。
                f"目前為 {wavelet_level}。"
            )

        # 嘗試建立小波物件以驗證 PyWavelets 是否支援指定的小波基底名稱。
        try:
            # 測試實例化指定名稱的小波物件。
            pywt.Wavelet(wavelet)
        # 若小波名稱無效則捕捉錯誤並拋出明確提示訊息。
        except ValueError as error:
            # 拋出不支援該小波名稱的數值錯誤。
            raise ValueError(
                f"PyWavelets 不支援小波:{wavelet}"
            ) from error

        # 儲存驗證通過的小波基底函數名稱。
        self.wavelet = wavelet

        # 儲存期望執行的小波分解層數。
        self.wavelet_level = wavelet_level

        # 儲存訊號邊界延拓處理模式。
        self.wavelet_mode = wavelet_mode

    # 定義前向傳播方法依設定演算法融合三路特徵並維持原始輸出形狀。
    def forward(
        self,
        # 接收第一流彩色影像 VGG16 特徵張量。
        feature_rgb_vgg16: Tensor,
        # 接收第二流彩色影像 GoogLeNet 特徵張量。
        feature_rgb_googlenet: Tensor,
        # 接收第三流梯度影像 VGG16 特徵張量。
        feature_gradient_vgg16: Tensor,
    ) -> Tensor:

        # 呼叫內部驗證方法確認三路特徵皆符合融合前提條件。
        self._validate_features(
            # 傳入第一流特徵張量。
            feature_rgb_vgg16,
            # 傳入第二流特徵張量。
            feature_rgb_googlenet,
            # 傳入第三流特徵張量。
            feature_gradient_vgg16,
        )

        # 若融合方法為逐位置相加則呼叫相加融合方法並回傳結果。
        if self.method == FusionMethod.SUM:
            # 執行三路特徵逐元素相加運算。
            return self._sum_fusion(
                # 傳入第一流特徵張量。
                feature_rgb_vgg16,
                # 傳入第二流特徵張量。
                feature_rgb_googlenet,
                # 傳入第三流特徵張量。
                feature_gradient_vgg16,
            )

        # 若融合方法為逐位置平均則呼叫平均融合方法並回傳結果。
        if self.method == FusionMethod.MEAN:
            # 執行三路特徵逐元素算術平均運算。
            return self._mean_fusion(
                # 傳入第一流特徵張量。
                feature_rgb_vgg16,
                # 傳入第二流特徵張量。
                feature_rgb_googlenet,
                # 傳入第三流特徵張量。
                feature_gradient_vgg16,
            )

        # 若融合方法為逐位置最大值則呼叫最大值融合方法並回傳結果。
        if self.method == FusionMethod.MAXIMUM:
            # 執行三路特徵逐元素取最大值運算。
            return self._maximum_fusion(
                # 傳入第一流特徵張量。
                feature_rgb_vgg16,
                # 傳入第二流特徵張量。
                feature_rgb_googlenet,
                # 傳入第三流特徵張量。
                feature_gradient_vgg16,
            )

        # 若融合方法為小波融合則呼叫三流小波分解重建方法並回傳結果。
        if self.method == FusionMethod.WAVELET:
            # 執行兩階段二維離散小波特徵融合運算。
            return self._three_stream_wavelet_fusion(
                # 傳入第一流特徵張量。
                feature_rgb_vgg16,
                # 傳入第二流特徵張量。
                feature_rgb_googlenet,
                # 傳入第三流特徵張量。
                feature_gradient_vgg16,
            )

        # 若出現未實作的列舉分支則拋出執行時期防呆錯誤。
        raise RuntimeError(
            f"尚未實作融合方法:{self.method}"
        )

    # 定義檢查所有輸入特徵張量型別、維度、形狀、裝置與數值有效性的靜態方法。
    @staticmethod
    def _validate_features(
        # 接收可變數量的輸入特徵張量。
        *features: Tensor,
    ) -> None:

        # 檢查傳入的特徵張量總數是否恰好為三個。
        if len(features) != 3:
            # 若輸入數量不為三則拋出數值錯誤。
            raise ValueError(
                f"特徵融合需要三個輸入,目前收到 {len(features)} 個。"
            )

        # 取得第一流特徵張量作為後續所有比對的基準參考。
        reference = features[0]

        # 檢查基準輸入物件是否為 PyTorch 張量實例。
        if not isinstance(reference, Tensor):
            # 若非張量物件則拋出型別錯誤。
            raise TypeError(
                "輸入特徵必須是 torch.Tensor。"
            )

        # 檢查基準輸入張量是否為四維批次通道高寬結構。
        if reference.ndim != 4:
            # 若張量維度數不為 4 則拋出數值錯誤。
            raise ValueError(
                "輸入特徵必須是四維 NCHW Tensor,"
                f"目前 shape={tuple(reference.shape)}。"
            )

        # 依序走訪三路特徵張量並從 1 開始編號進行全面性驗證。
        for index, feature in enumerate(features, start=1):

            # 檢查目前特徵物件是否為 PyTorch 張量實例。
            if not isinstance(feature, Tensor):
                # 若非張量型別則拋出型別錯誤。
                raise TypeError(
                    f"第 {index} 流不是 torch.Tensor。"
                )

            # 檢查目前特徵張量是否為四維 NCHW 結構。
            if feature.ndim != 4:
                # 若維度數不為 4 則拋出數值錯誤。
                raise ValueError(
                    f"第 {index} 流必須為四維 NCHW Tensor,"
                    f"目前 shape={tuple(feature.shape)}。"
                )

            # 檢查目前特徵張量的形狀是否與基準張量完全相同。
            if feature.shape != reference.shape:
                # 若形狀不一致則拋出錯誤並列出三流各自的維度。
                raise ValueError(
                    # 說明三流形狀必須一致的錯誤原因。
                    "三流特徵 shape 必須完全一致。\n"
                    # 顯示第一流張量形狀。
                    f"第一流:{tuple(features[0].shape)}\n"
                    # 顯示第二流張量形狀。
                    f"第二流:{tuple(features[1].shape)}\n"
                    # 顯示第三流張量形狀。
                    f"第三流:{tuple(features[2].shape)}"
                )

            # 檢查目前特徵張量是否位於與基準張量相同的硬體裝置。
            if feature.device != reference.device:
                # 若硬體裝置不同則拋出錯誤並列出各自裝置名稱。
                raise ValueError(
                    # 說明三流必須位於相同運算裝置。
                    "三流特徵必須位於相同 device。\n"
                    # 顯示第一流所在裝置。
                    f"第一流:{features[0].device}\n"
                    # 顯示目前檢查流所在裝置。
                    f"第 {index} 流:{feature.device}"
                )

            # 檢查目前特徵張量的資料型別是否與基準張量完全一致。
            if feature.dtype != reference.dtype:
                # 若資料型別不同則拋出錯誤並列出各自型別。
                raise ValueError(
                    # 說明三流必須具有相同數值型別。
                    "三流特徵必須具有相同 dtype。\n"
                    # 顯示第一流資料型別。
                    f"第一流:{features[0].dtype}\n"
                    # 顯示目前檢查流資料型別。
                    f"第 {index} 流:{feature.dtype}"
                )

            # 檢查目前特徵張量內所有元素是否皆為有限數值。
            if not torch.isfinite(feature).all():
                # 若包含 NaN 或無窮大數值則拋出數值錯誤。
                raise ValueError(
                    f"第 {index} 流包含 NaN 或 Inf。"
                )

    # 定義將三路特徵張量逐位置直接相加的靜態融合方法。
    @staticmethod
    def _sum_fusion(
        # 接收第一組特徵張量。
        feature_a: Tensor,
        # 接收第二組特徵張量。
        feature_b: Tensor,
        # 接收第三組特徵張量。
        feature_c: Tensor,
    ) -> Tensor:

        # 執行三組特徵張量的逐元素加法並回傳結果。
        return feature_a + feature_b + feature_c

    # 定義計算三路特徵張量逐位置算術平均值的靜態融合方法。
    @staticmethod
    def _mean_fusion(
        # 接收第一組特徵張量。
        feature_a: Tensor,
        # 接收第二組特徵張量。
        feature_b: Tensor,
        # 接收第三組特徵張量。
        feature_c: Tensor,
    ) -> Tensor:

        # 沿著新增的第零維度將三組特徵張量堆疊為五維張量。
        stacked_features = torch.stack(
            # 傳入包含三流特徵張量的串列。
            [feature_a, feature_b, feature_c],
            # 指定在索引 0 的位置建立堆疊維度。
            dim=0,
        )

        # 沿著第零維度計算三組特徵的平均值並還原為四維張量回傳。
        return torch.mean(
            # 傳入堆疊後的五維特徵張量。
            stacked_features,
            # 指定沿著第零維度計算算術平均。
            dim=0,
        )

    # 定義選取三路特徵張量在每個位置最大數值的靜態融合方法。
    @staticmethod
    def _maximum_fusion(
        # 接收第一組特徵張量。
        feature_a: Tensor,
        # 接收第二組特徵張量。
        feature_b: Tensor,
        # 接收第三組特徵張量。
        feature_c: Tensor,
    ) -> Tensor:

        # 沿著新增的第零維度將三組特徵張量堆疊為五維張量。
        stacked_features = torch.stack(
            # 傳入包含三流特徵張量的串列。
            [feature_a, feature_b, feature_c],
            # 指定在索引 0 的位置建立堆疊維度。
            dim=0,
        )

        # 沿著第零維度取出每個對應位置的最大值並回傳四維張量。
        return torch.amax(
            # 傳入堆疊後的五維特徵張量。
            stacked_features,
            # 指定沿著第零維度比較並保留最大值。
            dim=0,
        )

    # 定義分兩階段以離散小波變換融合三路特徵張量的方法。
    def _three_stream_wavelet_fusion(
        self,
        # 接收第一流彩色影像 VGG16 特徵張量。
        feature_rgb_vgg16: Tensor,
        # 接收第二流彩色影像 GoogLeNet 特徵張量。
        feature_rgb_googlenet: Tensor,
        # 接收第三流梯度影像 VGG16 特徵張量。
        feature_gradient_vgg16: Tensor,
    ) -> Tensor:

        # 記錄輸入張量原本所在的硬體裝置以便融合完成後還原。
        original_device = feature_rgb_vgg16.device

        # 記錄輸入張量原本的資料型別以便融合完成後還原。
        original_dtype = feature_rgb_vgg16.dtype

        # 記錄輸入張量原本的維度形狀用於最終驗證。
        original_shape = feature_rgb_vgg16.shape

        # 將第一流特徵分離計算圖並轉為 CPU 單精度浮點數 NumPy 陣列。
        feature_a = (
            # 先從計算圖中分離張量。
            feature_rgb_vgg16
            .detach()
            # 轉換為 32 位元浮點數型別。
            .to(dtype=torch.float32)
            # 搬移至 CPU 記憶體。
            .cpu()
            # 轉換為 NumPy 陣列物件。
            .numpy()
        )

        # 將第二流特徵分離計算圖並轉為 CPU 單精度浮點數 NumPy 陣列。
        feature_b = (
            # 先從計算圖中分離張量。
            feature_rgb_googlenet
            .detach()
            # 轉換為 32 位元浮點數型別。
            .to(dtype=torch.float32)
            # 搬移至 CPU 記憶體。
            .cpu()
            # 轉換為 NumPy 陣列物件。
            .numpy()
        )

        # 將第三流特徵分離計算圖並轉為 CPU 單精度浮點數 NumPy 陣列。
        feature_c = (
            # 先從計算圖中分離張量。
            feature_gradient_vgg16
            .detach()
            # 轉換為 32 位元浮點數型別。
            .to(dtype=torch.float32)
            # 搬移至 CPU 記憶體。
            .cpu()
            # 轉換為 NumPy 陣列物件。
            .numpy()
        )

        # 從第一流陣列解包取得批次大小、通道數、高度與寬度。
        batch_size, channels, height, width = feature_a.shape

        # 預先配置與輸入相同形狀的未初始化浮點數陣列以存放融合結果。
        fused_result = np.empty(
            # 指定輸出陣列的四維形狀。
            shape=(
                # 設定批次大小。
                batch_size,
                # 設定通道數量。
                channels,
                # 設定特徵圖高度。
                height,
                # 設定特徵圖寬度。
                width,
            ),
            # 指定陣列元素資料型別為 float32。
            dtype=np.float32,
        )

        # 依序走訪批次中的每一筆資料樣本。
        for batch_index in range(batch_size):

            # 依序走訪每一筆樣本中的所有特徵通道。
            for channel_index in range(channels):

                # 取出目前批次與通道的第一流彩色 VGG16 二維特徵圖。
                rgb_vgg_map = feature_a[
                    # 指定批次索引。
                    batch_index,
                    # 指定通道索引。
                    channel_index,
                ]

                # 取出目前批次與通道的第二流彩色 GoogLeNet 二維特徵圖。
                rgb_googlenet_map = feature_b[
                    # 指定批次索引。
                    batch_index,
                    # 指定通道索引。
                    channel_index,
                ]

                # 取出目前批次與通道的第三流梯度 VGG16 二維特徵圖。
                gradient_vgg_map = feature_c[
                    # 指定批次索引。
                    batch_index,
                    # 指定通道索引。
                    channel_index,
                ]

                # 執行第一階段小波融合合併兩路彩色影像模型的二維特徵圖。
                first_stage_fusion = self._wavelet_fuse_pair(
                    # 傳入彩色 VGG16 二維特徵圖。
                    rgb_vgg_map,
                    # 傳入彩色 GoogLeNet 二維特徵圖。
                    rgb_googlenet_map,
                )

                # 執行第二階段小波融合將第一階段結果與梯度影像特徵圖合併。
                final_stage_fusion = self._wavelet_fuse_pair(
                    # 傳入第一階段融合後的二維特徵圖。
                    first_stage_fusion,
                    # 傳入梯度 VGG16 二維特徵圖。
                    gradient_vgg_map,
                )

                # 調整小波逆變換後的空間尺寸以符合原始高度與寬度並存入結果陣列。
                fused_result[
                    # 指定批次索引。
                    batch_index,
                    # 指定通道索引。
                    channel_index,
                ] = self._restore_spatial_shape(
                    # 傳入第二階段最終重建的二維特徵圖。
                    final_stage_fusion,
                    # 指定還原的目標高度。
                    target_height=height,
                    # 指定還原的目標寬度。
                    target_width=width,
                )

        # 將融合結果 NumPy 陣列轉回 PyTorch 張量並移至原始裝置與資料型別。
        fused_tensor = torch.from_numpy(
            # 傳入完成所有通道融合的 NumPy 陣列。
            fused_result
        ).to(
            # 還原至輸入張量原本所在的運算裝置。
            device=original_device,
            # 還原至輸入張量原本的數值資料型別。
            dtype=original_dtype,
        )

        # 檢查最終輸出張量的形狀是否與輸入形狀完全一致。
        if fused_tensor.shape != original_shape:
            # 若輸出維度異常則拋出執行時期錯誤。
            raise RuntimeError(
                # 顯示小波融合輸出尺寸異常的標題。
                "Wavelet Fusion 輸出尺寸異常。\n"
                # 顯示預期的張量維度。
                f"預期:{tuple(original_shape)}\n"
                # 顯示實際產生的張量維度。
                f"實際:{tuple(fused_tensor.shape)}"
            )

        # 回傳完成三路小波融合的特徵張量。
        return fused_tensor

    # 定義對兩張二維特徵圖執行小波分解、係數融合與逆變換重建的方法。
    def _wavelet_fuse_pair(
        self,
        # 接收第一張二維特徵圖陣列。
        feature_map_a: np.ndarray,
        # 接收第二張二維特徵圖陣列。
        feature_map_b: np.ndarray,
    ) -> np.ndarray:

        # 檢查第一張特徵圖是否為二維陣列結構。
        if feature_map_a.ndim != 2:
            # 若非二維陣列則拋出數值錯誤。
            raise ValueError(
                "feature_map_a 必須是二維陣列,"
                f"目前 shape={feature_map_a.shape}。"
            )

        # 檢查第二張特徵圖是否為二維陣列結構。
        if feature_map_b.ndim != 2:
            # 若非二維陣列則拋出數值錯誤。
            raise ValueError(
                "feature_map_b 必須是二維陣列,"
                f"目前 shape={feature_map_b.shape}。"
            )

        # 若兩張特徵圖的空間尺寸不同則先裁切對齊至兩者共同的最小尺寸。
        if feature_map_a.shape != feature_map_b.shape:
            # 計算兩張特徵圖高度的較小值作為目標高度。
            target_height = min(
                # 取得第一張特徵圖的高度。
                feature_map_a.shape[0],
                # 取得第二張特徵圖的高度。
                feature_map_b.shape[0],
            )
            # 計算兩張特徵圖寬度的較小值作為目標寬度。
            target_width = min(
                # 取得第一張特徵圖的寬度。
                feature_map_a.shape[1],
                # 取得第二張特徵圖的寬度。
                feature_map_b.shape[1],
            )

            # 將第一張特徵圖空間尺寸調整為共同目標尺寸。
            feature_map_a = self._restore_spatial_shape(
                # 傳入第一張特徵圖。
                feature_map_a,
                # 設定目標高度。
                target_height=target_height,
                # 設定目標寬度。
                target_width=target_width,
            )
            # 將第二張特徵圖空間尺寸調整為共同目標尺寸。
            feature_map_b = self._restore_spatial_shape(
                # 傳入第二張特徵圖。
                feature_map_b,
                # 設定目標高度。
                target_height=target_height,
                # 設定目標寬度。
                target_width=target_width,
            )

        # 根據特徵圖尺寸計算不超過硬體數學上限的實際小波分解層數。
        actual_level = self._get_valid_wavelet_level(
            # 傳入對齊後的特徵圖高度。
            height=feature_map_a.shape[0],
            # 傳入對齊後的特徵圖寬度。
            width=feature_map_a.shape[1],
        )

        # 對第一張二維特徵圖執行多層二維離散小波分解。
        coefficients_a = pywt.wavedec2(
            # 傳入第一張特徵圖資料。
            data=feature_map_a,
            # 指定小波基底名稱。
            wavelet=self.wavelet,
            # 指定邊界延拓模式。
            mode=self.wavelet_mode,
            # 指定實際分解層數。
            level=actual_level,
        )

        # 對第二張二維特徵圖執行多層二維離散小波分解。
        coefficients_b = pywt.wavedec2(
            # 傳入第二張特徵圖資料。
            data=feature_map_b,
            # 指定小波基底名稱。
            wavelet=self.wavelet,
            # 指定邊界延拓模式。
            mode=self.wavelet_mode,
            # 指定實際分解層數。
            level=actual_level,
        )

        # 依照低頻取最大與高頻取最小的規則合併兩組小波係數。
        fused_coefficients = self._fuse_wavelet_coefficients(
            # 傳入第一張圖的小波係數序列。
            coefficients_a,
            # 傳入第二張圖的小波係數序列。
            coefficients_b,
        )

        # 使用合併後的小波係數執行二維離散小波逆變換以重建特徵圖。
        reconstructed = pywt.waverec2(
            # 傳入融合後的各層小波係數。
            coeffs=fused_coefficients,
            # 指定小波基底名稱。
            wavelet=self.wavelet,
            # 指定邊界延拓模式。
            mode=self.wavelet_mode,
        )

        # 將重建後的特徵圖統一轉換為單精度浮點數格式並回傳。
        return reconstructed.astype(
            # 指定目標資料型別為 float32。
            np.float32,
            # 若型別已相符則避免不必要的記憶體複製。
            copy=False,
        )

    # 定義合併兩組二維小波分解係數的靜態方法。
    @staticmethod
    def _fuse_wavelet_coefficients(
        # 接收第一組小波係數序列。
        coefficients_a: Sequence,
        # 接收第二組小波係數序列。
        coefficients_b: Sequence,
    ) -> list:

        # 檢查兩組小波係數的分解層數長度是否相同。
        if len(coefficients_a) != len(coefficients_b):
            # 若層數不一致則拋出數值錯誤。
            raise ValueError(
                "兩組小波係數層數不一致。"
            )

        # 對最深層的近似低頻係數逐位置取兩者的較大值進行融合。
        fused_approximation = np.maximum(
            # 取得第一組的低頻近似係數陣列。
            coefficients_a[0],
            # 取得第二組的低頻近似係數陣列。
            coefficients_b[0],
        )

        # 初始化存放融合係數的串列並將低頻近似係數作為第一個元素。
        fused_coefficients: list = [
            # 放入融合後的低頻近似係數。
            fused_approximation
        ]

        # 逐層走訪從最深層到最淺層的各級高頻細節係數元組。
        for detail_a, detail_b in zip(
            # 取得第一組的所有高頻細節係數。
            coefficients_a[1:],
            # 取得第二組的所有高頻細節係數。
            coefficients_b[1:],
        ):

            # 檢查每層高頻細節係數是否皆包含水平、垂直與對角三個子帶。
            if len(detail_a) != 3 or len(detail_b) != 3:
                # 若子帶數量不為 3 則拋出結構錯誤。
                raise ValueError(
                    "二維小波高頻係數應包含 "
                    "horizontal、vertical、diagonal 三組。"
                )

            # 逐位置取兩組水平方向高頻細節係數的較小值。
            fused_horizontal = np.minimum(
                # 取得第一組的水平細節係數。
                detail_a[0],
                # 取得第二組的水平細節係數。
                detail_b[0],
            )

            # 逐位置取兩組垂直方向高頻細節係數的較小值。
            fused_vertical = np.minimum(
                # 取得第一組的垂直細節係數。
                detail_a[1],
                # 取得第二組的垂直細節係數。
                detail_b[1],
            )

            # 逐位置取兩組對角方向高頻細節係數的較小值。
            fused_diagonal = np.minimum(
                # 取得第一組的對角細節係數。
                detail_a[2],
                # 取得第二組的對角細節係數。
                detail_b[2],
            )

            # 將該層融合後的三個方向高頻係數組成元組加入結果串列。
            fused_coefficients.append(
                (
                    # 放入融合後的水平細節係數。
                    fused_horizontal,
                    # 放入融合後的垂直細節係數。
                    fused_vertical,
                    # 放入融合後的對角細節係數。
                    fused_diagonal,
                )
            )

        # 回傳可直接供 waverec2 重建使用的完整係數串列。
        return fused_coefficients

    # 定義依據特徵圖空間解析度與濾波器長度計算合法最大分解層數的方法。
    def _get_valid_wavelet_level(
        self,
        # 接收特徵圖的高度像素數。
        height: int,
        # 接收特徵圖的寬度像素數。
        width: int,
    ) -> int:

        # 根據小波名稱建立小波物件以取得分解濾波器長度。
        wavelet = pywt.Wavelet(
            # 傳入設定的小波基底名稱。
            self.wavelet
        )

        # 計算特徵圖高度方向所能支援的最大離散小波分解層數。
        maximum_height_level = pywt.dwt_max_level(
            # 傳入高度方向的資料長度。
            data_len=height,
            # 傳入小波分解濾波器的長度。
            filter_len=wavelet.dec_len,
        )

        # 計算特徵圖寬度方向所能支援的最大離散小波分解層數。
        maximum_width_level = pywt.dwt_max_level(
            # 傳入寬度方向的資料長度。
            data_len=width,
            # 傳入小波分解濾波器的長度。
            filter_len=wavelet.dec_len,
        )

        # 取高度與寬度最大分解層數中的較小值作為雙向合法上限。
        maximum_valid_level = min(
            # 傳入高度方向最大層數。
            maximum_height_level,
            # 傳入寬度方向最大層數。
            maximum_width_level,
        )

        # 若計算出的合法最大分解層數小於 1 代表尺寸過小無法分解。
        if maximum_valid_level < 1:
            # 拋出特徵圖尺寸過小無法執行小波分解的數值錯誤。
            raise ValueError(
                # 顯示尺寸過小的錯誤原因。
                "目前特徵圖尺寸過小,無法執行小波分解。\n"
                # 附上目前特徵圖的高寬資訊。
                f"Height={height}, Width={width}, "
                # 附上目前使用的小波名稱。
                f"Wavelet={self.wavelet}"
            )

        # 回傳使用者期望層數與數學合法上限兩者中的較小值。
        return min(
            # 傳入設定的目標分解層數。
            self.wavelet_level,
            # 傳入計算出的合法最大層數。
            maximum_valid_level,
        )

    # 定義透過裁切或邊緣填補將二維特徵圖還原至指定高寬的靜態方法。
    @staticmethod
    def _restore_spatial_shape(
        # 接收待調整尺寸的二維特徵圖陣列。
        feature_map: np.ndarray,
        # 接收目標特徵圖高度。
        target_height: int,
        # 接收目標特徵圖寬度。
        target_width: int,
    ) -> np.ndarray:

        # 將輸入特徵圖統一轉換為單精度浮點數 NumPy 陣列。
        output = np.asarray(
            # 傳入待轉換的特徵圖陣列。
            feature_map,
            # 指定元素資料型別為 float32。
            dtype=np.float32,
        )

        # 若實際尺寸大於目標尺寸則直接裁切保留左上角對齊的目標區域。
        output = output[
            # 限制高度維度不超過目標高度。
            :target_height,
            # 限制寬度維度不超過目標寬度。
            :target_width,
        ]

        # 取得經過裁切處理後的目前實際高度與寬度。
        current_height, current_width = output.shape

        # 計算高度方向尚需向下方填補的列數。
        pad_height = max(
            # 計算目標高度與目前高度的差值。
            target_height - current_height,
            # 確保填補量不小於零。
            0,
        )

        # 計算寬度方向尚需向右方填補的行數。
        pad_width = max(
            # 計算目標寬度與目前寬度的差值。
            target_width - current_width,
            # 確保填補量不小於零。
            0,
        )

        # 若任一方向尺寸仍小於目標尺寸則複製邊緣像素值進行補齊。
        if pad_height > 0 or pad_width > 0:
            # 使用邊緣延拓模式填補不足的右側與下方區域。
            output = np.pad(
                # 傳入需進行邊緣填補的二維陣列。
                output,
                # 設定上方與左側補零而下方與右側依差值填補。
                pad_width=(
                    # 設定高度方向上方補 0 列且下方補 pad_height 列。
                    (0, pad_height),
                    # 設定寬度方向左側補 0 行且右側補 pad_width 行。
                    (0, pad_width),
                ),
                # 指定使用邊緣像素複製模式進行填補。
                mode="edge",
            )

        # 回傳尺寸完全符合目標高寬的二維特徵圖陣列。
        return output


# 判斷當前腳本是否作為主程式直接執行以測試四種特徵融合功能。
if __name__ == "__main__":

    # 根據系統 CUDA 支援狀態自動選擇 GPU 或 CPU 運算裝置。
    device = torch.device(
        # 若 CUDA 可用則選擇 cuda 否則退回使用 cpu。
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 定義標準三流輸出特徵的測試張量維度元組。
    expected_shape = (
        # 設定批次大小為 1。
        1,
        # 設定通道數為 512。
        512,
        # 設定特徵圖高度為 128。
        128,
        # 設定特徵圖寬度為 153。
        153,
    )

    # 建立符合第一流尺寸的隨機常態分佈模擬特徵張量。
    feature_rgb_vgg16 = torch.randn(
        # 傳入標準測試張量維度。
        expected_shape,
        # 將張量建立於選定的運算裝置上。
        device=device,
    )

    # 建立符合第二流尺寸的隨機常態分佈模擬特徵張量。
    feature_rgb_googlenet = torch.randn(
        # 傳入標準測試張量維度。
        expected_shape,
        # 將張量建立於選定的運算裝置上。
        device=device,
    )

    # 建立符合第三流尺寸的隨機常態分佈模擬特徵張量。
    feature_gradient_vgg16 = torch.randn(
        # 傳入標準測試張量維度。
        expected_shape,
        # 將張量建立於選定的運算裝置上。
        device=device,
    )


    # 依序走訪相加、平均與最大值三種逐位置融合方法進行測試。
    for method in [
        # 測試逐位置相加融合方法。
        FusionMethod.SUM,
        # 測試逐位置平均融合方法。
        FusionMethod.MEAN,
        # 測試逐位置取最大值融合方法。
        FusionMethod.MAXIMUM,
    ]:

        # 實例化指定融合方法的特徵融合模型並搬移至測試裝置。
        fusion_model = FeatureFusionModel(
            # 傳入目前迴圈測試的融合演算法列舉。
            method=method,
        ).to(device)

        # 關閉梯度計算以模擬推論階段執行特徵融合。
        with torch.inference_mode():
            # 將三組模擬特徵送入融合模型計算輸出結果。
            fused_feature = fusion_model(
                # 傳入第一流模擬特徵。
                feature_rgb_vgg16,
                # 傳入第二流模擬特徵。
                feature_rgb_googlenet,
                # 傳入第三流模擬特徵。
                feature_gradient_vgg16,
            )

        # 格式化對齊並印出融合方法名稱與輸出張量形狀。
        print(
            # 左對齊顯示融合方法字串名稱。
            f"{method.value:10s}: "
            # 顯示融合後輸出張量的形狀元組。
            f"{tuple(fused_feature.shape)}"
        )

        # 斷言融合後的輸出張量形狀必須與預期形狀完全相符。
        assert tuple(
            # 取得融合輸出張量的形狀元組。
            fused_feature.shape
        ) == expected_shape


    # 定義用於快速驗證小波融合的較小通道數測試維度元組。
    wavelet_test_shape = (
        # 設定批次大小為 1。
        1,
        # 設定測試通道數為 4 以加速 CPU 小波運算測試。
        4,
        # 設定特徵圖高度為 128。
        128,
        # 設定特徵圖寬度為 153。
        153,
    )

    # 建立小波融合測試用的第一流隨機特徵張量。
    wavelet_feature_a = torch.randn(
        # 傳入小波測試張量維度。
        wavelet_test_shape,
        # 配置於選定的運算裝置上。
        device=device,
    )

    # 建立小波融合測試用的第二流隨機特徵張量。
    wavelet_feature_b = torch.randn(
        # 傳入小波測試張量維度。
        wavelet_test_shape,
        # 配置於選定的運算裝置上。
        device=device,
    )

    # 建立小波融合測試用的第三流隨機特徵張量。
    wavelet_feature_c = torch.randn(
        # 傳入小波測試張量維度。
        wavelet_test_shape,
        # 配置於選定的運算裝置上。
        device=device,
    )

    # 實例化採用五層 db1 小波變換的特徵融合模型。
    wavelet_fusion_model = FeatureFusionModel(
        # 指定融合方法為小波變換。
        method=FusionMethod.WAVELET,
        # 指定小波基底為 db1。
        wavelet="db1",
        # 指定小波分解層數為 5。
        wavelet_level=5,
    )

    # 關閉梯度計算並執行小波特徵融合前向測試。
    with torch.inference_mode():
        # 呼叫小波融合模型合併三組測試特徵張量。
        wavelet_result = wavelet_fusion_model(
            # 傳入第一組小波測試特徵。
            wavelet_feature_a,
            # 傳入第二組小波測試特徵。
            wavelet_feature_b,
            # 傳入第三組小波測試特徵。
            wavelet_feature_c,
        )

    # 印出小波融合方法名稱與最終輸出張量形狀。
    print(
        # 左對齊顯示 wavelet 方法標籤。
        f"{'wavelet':10s}: "
        # 顯示小波融合結果的張量形狀元組。
        f"{tuple(wavelet_result.shape)}"
    )

    # 斷言小波融合輸出張量的空間與通道維度必須與輸入完全一致。
    assert tuple(
        # 取得小波融合結果張量的形狀元組。
        wavelet_result.shape
    ) == wavelet_test_shape

    # 印出所有融合方法皆通過尺寸驗證的確認訊息。
    print("Feature Fusion 尺寸驗證成功。")