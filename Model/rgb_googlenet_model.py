from typing import Tuple

import torch
from torch import Tensor
import torch.nn as nn


# 宣告BasicConv2d類別，後續註解簡稱模型(nn.Module)繼承PyTorch神經網路並追蹤模型所有權重和梯度，不必自行計算微積分
class BasicConv2d(nn.Module):

    # __init__ 是初始化函數，負責準備這個模組會用到的所有屬性
    def __init__(
        self,
        # 輸入的通道數
        in_channels: int,
        # 輸出的通道數
        out_channels: int,
        # 捲積核大小
        kernel_size,
        stride=1,
        padding=0,
    ) -> None:
        # 呼叫父類別 (nn.Module) 的初始化函數，這是 PyTorch 的規定動作
        super().__init__()
        # 自定義捲基層
        self.conv = nn.Conv2d(
            # 輸入通道數
            in_channels=in_channels,
            # 輸出通道數
            out_channels=out_channels,
            # 捲積核大小
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            # 幫每個輸出的通道 (Channel) 額外準備一個專屬的常數 bias，在卷積乘法算完之後，把這個 bias 加上去。
            bias=True,
        )
        # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。       
        self.relu = nn.ReLU(inplace=True)
    # 前向傳播函數
    def forward(self, x: Tensor) -> Tensor:
        # 資料先進入卷積層，萃取特徵
        x = self.conv(x)
        # 再進入ReLu非線性轉換
        x = self.relu(x)
        return x


# 自定義inception模組
class Inception(nn.Module):

    def __init__(
        self,
        # 輸入的通道數
        in_channels: int,
        # 分支 1：1x1 卷積的輸出通道數
        ch1x1: int,
        # 分支 2：3x3 卷積「前」的 1x1 降維通道數
        ch3x3_reduce: int,
        # 分支 2：3x3 卷積的輸出通道數
        ch3x3: int,
        # 分支 3：5x5 卷積「前」的 1x1 降維通道數
        ch5x5_reduce: int,
        # 分支 3：5x5 卷積的輸出通道數
        ch5x5: int,
        # 分支 4：池化層「後」的 1x1 降維通道數
        pool_proj: int,
    ) -> None:
        super().__init__()
        # 分支 1：1x1 卷積
        self.branch1 = BasicConv2d(
            in_channels=in_channels,
            out_channels=ch1x1,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        # 分支 2：1x1 卷積降維 -> 3x3 卷積
        self.branch2 = nn.Sequential(
            BasicConv2d(
                in_channels=in_channels,
                out_channels=ch3x3_reduce,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
            BasicConv2d(
                in_channels=ch3x3_reduce,
                out_channels=ch3x3,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
        )

        # 分支 3：1x1 卷積降維 -> 5x5 卷積
        self.branch3 = nn.Sequential(
            BasicConv2d(
                in_channels=in_channels,
                out_channels=ch5x5_reduce,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
            BasicConv2d(
                in_channels=ch5x5_reduce,
                out_channels=ch5x5,
                kernel_size=5,
                stride=1,
                padding=2,
            ),
        )

       
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(
                kernel_size=3,
                stride=1,
                padding=1,
                ceil_mode=True,
            ),
            BasicConv2d(
                in_channels=in_channels,
                out_channels=pool_proj,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
        )

    def forward(self, x: Tensor) -> Tensor:
        branch1_output = self.branch1(x)
        branch2_output = self.branch2(x)
        branch3_output = self.branch3(x)
        branch4_output = self.branch4(x)

        # PyTorch Tensor 格式：
        # [Batch, Channel, Height, Width]
        #
        # 因此 dim=1 代表沿通道方向拼接。
        output = torch.cat(
            [
                branch1_output,
                branch2_output,
                branch3_output,
                branch4_output,
            ],
            dim=1,
        )

        return output


# ============================================================
# 第二流模型：RGB + GoogLeNet
# ============================================================
class RGBGoogLeNetModel(nn.Module):
    """
    第二流模型：

    RGB Image
        ↓
    GoogLeNet Stem
        ↓
    Inception 3a
        ↓
    Inception 3b
        ↓
    MaxPool
        ↓
    Inception 4a
        ↓
    Inception 4b
        ↓
    Inception 4c
        ↓
    Feature Maps

    網路在 Inception 4c 結束。

    不包含：
    - Inception 4d
    - Inception 4e
    - Inception 5a
    - Inception 5b
    - Average Pooling
    - Dropout
    - Fully Connected Layer
    - Softmax

    輸入：
        [B, 3, H, W]

    皇上的影像：
        寬 2448、高 2048

    PyTorch 輸入：
        [B, 3, 2048, 2448]

    最終輸出：
        [B, 512, 128, 153]
    """

    def __init__(self, freeze_backbone: bool = False) -> None:
        super().__init__()

        # ====================================================
        # GoogLeNet Stem
        # ====================================================

        # ----------------------------------------------------
        # Conv1
        #
        # 輸入：
        # [B, 3, 2048, 2448]
        #
        # 輸出：
        # [B, 64, 1024, 1224]
        # ----------------------------------------------------
        self.conv1 = BasicConv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
        )

        # ----------------------------------------------------
        # MaxPool1
        #
        # [B, 64, 1024, 1224]
        # →
        # [B, 64, 512, 612]
        #
        # ceil_mode=True：
        # 符合 GoogLeNet Table 1 的尺寸計算邏輯。
        # ----------------------------------------------------
        self.maxpool1 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            ceil_mode=True,
        )

        # ----------------------------------------------------
        # 第一個 LRN
        # 不改變 Tensor 尺寸
        # ----------------------------------------------------
        self.lrn1 = nn.LocalResponseNorm(
            size=5,
            alpha=0.0001,
            beta=0.75,
            k=2.0,
        )

        # ----------------------------------------------------
        # Conv2：1×1
        #
        # 通道：
        # 64 → 64
        #
        # 空間尺寸不變。
        # ----------------------------------------------------
        self.conv2 = BasicConv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        # ----------------------------------------------------
        # Conv3：3×3
        #
        # 通道：
        # 64 → 192
        #
        # 空間尺寸不變。
        # ----------------------------------------------------
        self.conv3 = BasicConv2d(
            in_channels=64,
            out_channels=192,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # ----------------------------------------------------
        # 第二個 LRN
        # 不改變 Tensor 尺寸
        # ----------------------------------------------------
        self.lrn2 = nn.LocalResponseNorm(
            size=5,
            alpha=0.0001,
            beta=0.75,
            k=2.0,
        )

        # ----------------------------------------------------
        # MaxPool2
        #
        # [B, 192, 512, 612]
        # →
        # [B, 192, 256, 306]
        # ----------------------------------------------------
        self.maxpool2 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            ceil_mode=True,
        )

        # ====================================================
        # Inception 3a
        # ====================================================
        # 輸入通道：192
        #
        # 四個分支輸出：
        # Branch 1 = 64
        # Branch 2 = 128
        # Branch 3 = 32
        # Branch 4 = 32
        #
        # 總輸出：
        # 64 + 128 + 32 + 32 = 256
        # ====================================================
        self.inception3a = Inception(
            in_channels=192,
            ch1x1=64,
            ch3x3_reduce=96,
            ch3x3=128,
            ch5x5_reduce=16,
            ch5x5=32,
            pool_proj=32,
        )

        # ====================================================
        # Inception 3b
        # ====================================================
        # 輸入通道：256
        #
        # 總輸出：
        # 128 + 192 + 96 + 64 = 480
        # ====================================================
        self.inception3b = Inception(
            in_channels=256,
            ch1x1=128,
            ch3x3_reduce=128,
            ch3x3=192,
            ch5x5_reduce=32,
            ch5x5=96,
            pool_proj=64,
        )

        # ----------------------------------------------------
        # MaxPool3
        #
        # [B, 480, 256, 306]
        # →
        # [B, 480, 128, 153]
        # ----------------------------------------------------
        self.maxpool3 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            ceil_mode=True,
        )

        # ====================================================
        # Inception 4a
        # ====================================================
        # 總輸出：
        # 192 + 208 + 48 + 64 = 512
        # ====================================================
        self.inception4a = Inception(
            in_channels=480,
            ch1x1=192,
            ch3x3_reduce=96,
            ch3x3=208,
            ch5x5_reduce=16,
            ch5x5=48,
            pool_proj=64,
        )

        # ====================================================
        # Inception 4b
        # ====================================================
        # 總輸出：
        # 160 + 224 + 64 + 64 = 512
        # ====================================================
        self.inception4b = Inception(
            in_channels=512,
            ch1x1=160,
            ch3x3_reduce=112,
            ch3x3=224,
            ch5x5_reduce=24,
            ch5x5=64,
            pool_proj=64,
        )

        # ====================================================
        # Inception 4c
        # ====================================================
        # 總輸出：
        # 128 + 256 + 64 + 64 = 512
        #
        # 網路在此結束。
        # ====================================================
        self.inception4c = Inception(
            in_channels=512,
            ch1x1=128,
            ch3x3_reduce=128,
            ch3x3=256,
            ch5x5_reduce=24,
            ch5x5=64,
            pool_proj=64,
        )

        self._initialize_weights()

        if freeze_backbone:
            self.freeze()

    # ========================================================
    # 權重初始化
    # ========================================================
    def _initialize_weights(self) -> None:
        """
        使用 Kaiming Normal 初始化卷積層。

        注意：
        目前模型未載入 ImageNet 預訓練權重。
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    # ========================================================
    # 凍結與解除凍結
    # ========================================================
    def freeze(self) -> None:
        """
        凍結所有參數。
        """
        for parameter in self.parameters():
            parameter.requires_grad = False

    def unfreeze(self) -> None:
        """
        解除所有參數凍結。
        """
        for parameter in self.parameters():
            parameter.requires_grad = True

    # ========================================================
    # Forward
    # ========================================================
    def forward(self, x: Tensor) -> Tensor:
        """
        正向傳播。

        輸出：
            Inception 4c feature maps
        """

        # Stem
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.lrn1(x)

        x = self.conv2(x)
        x = self.conv3(x)
        x = self.lrn2(x)
        x = self.maxpool2(x)

        # Inception 3
        x = self.inception3a(x)
        x = self.inception3b(x)

        # 降低空間尺寸
        x = self.maxpool3(x)

        # Inception 4
        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)

        # 直接輸出 Inception 4c feature
        return x

    # ========================================================
    # 顯示各階段 Tensor Shape
    # ========================================================
    def forward_with_shapes(
        self,
        x: Tensor,
    ) -> Tuple[Tensor, dict]:
        """
        除了執行 forward，亦記錄每個階段的 Tensor shape。

        用途：
        - 檢查網路尺寸
        - 製作簡報
        - 找出尺寸錯誤
        """
        shapes = {
            "input": tuple(x.shape)
        }

        x = self.conv1(x)
        shapes["conv1"] = tuple(x.shape)

        x = self.maxpool1(x)
        shapes["maxpool1"] = tuple(x.shape)

        x = self.lrn1(x)
        shapes["lrn1"] = tuple(x.shape)

        x = self.conv2(x)
        shapes["conv2_1x1"] = tuple(x.shape)

        x = self.conv3(x)
        shapes["conv3_3x3"] = tuple(x.shape)

        x = self.lrn2(x)
        shapes["lrn2"] = tuple(x.shape)

        x = self.maxpool2(x)
        shapes["maxpool2"] = tuple(x.shape)

        x = self.inception3a(x)
        shapes["inception3a"] = tuple(x.shape)

        x = self.inception3b(x)
        shapes["inception3b"] = tuple(x.shape)

        x = self.maxpool3(x)
        shapes["maxpool3"] = tuple(x.shape)

        x = self.inception4a(x)
        shapes["inception4a"] = tuple(x.shape)

        x = self.inception4b(x)
        shapes["inception4b"] = tuple(x.shape)

        x = self.inception4c(x)
        shapes["inception4c"] = tuple(x.shape)

        return x, shapes


# ============================================================
# 單獨測試
# ============================================================
if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"使用裝置：{device}")

    model = RGBGoogLeNetModel(
        freeze_backbone=False
    ).to(device)

    model.eval()

    # 皇上的原始影像：
    # 寬 = 2448
    # 高 = 2048
    #
    # PyTorch Tensor：
    # [Batch, Channel, Height, Width]
    test_input = torch.randn(
        1,
        3,
        2048,
        2448,
        device=device,
    )

    with torch.inference_mode():
        test_output, shape_records = model.forward_with_shapes(
            test_input
        )

    print("\n各階段 Tensor shape：")

    for layer_name, layer_shape in shape_records.items():
        print(f"{layer_name:15s}: {layer_shape}")

    expected_shape = (1, 512, 128, 153)

    print("\n預期輸出：", expected_shape)
    print("實際輸出：", tuple(test_output.shape))

    assert tuple(test_output.shape) == expected_shape, (
        "RGBGoogLeNetModel 輸出尺寸不符。\n"
        f"預期：{expected_shape}\n"
        f"實際：{tuple(test_output.shape)}"
    )

    print("\n尺寸驗證成功。")