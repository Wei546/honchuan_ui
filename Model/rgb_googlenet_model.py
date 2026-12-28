# 從 typing 模組匯入 Tuple 用於標註函式回傳的元組型別。
from typing import Tuple

# 匯入 PyTorch 核心套件用於建立與執行深度學習張量運算。
import torch
# 從 torch 模組匯入 Tensor 類別用於型別標註。
from torch import Tensor
# 匯入 PyTorch 神經網路模組別名為 nn。
import torch.nn as nn


# 定義結合二維卷積與線性整流激活的可重用基礎模組類別。
class BasicConv2d(nn.Module):

    # 定義初始化方法並設定卷積層與激活層的參數。
    def __init__(
        self,
        # 指定輸入特徵的通道數量。
        in_channels: int,
        # 指定卷積輸出的通道數量。
        out_channels: int,
        # 指定卷積核的空間尺寸。
        kernel_size,
        # 設定卷積滑動的步幅大小預設為 1。
        stride=1,
        # 設定特徵圖邊緣補零的寬度預設為 0。
        padding=0,
    ) -> None:
        # 呼叫父類別建構子以完成 PyTorch 模組內部註冊。
        super().__init__()
        # 建立包含偏差項的二維卷積層。
        self.conv = nn.Conv2d(
            # 傳入輸入特徵的通道數量。
            in_channels=in_channels,
            # 設定卷積輸出的通道數量。
            out_channels=out_channels,
            # 指定卷積核的空間尺寸。
            kernel_size=kernel_size,
            # 設定卷積運算的步幅大小。
            stride=stride,
            # 設定邊緣補零的像素寬度。
            padding=padding,
            # 為每個輸出通道配置可學習的偏差參數。
            bias=True,
        )
        # 建立原地運算的 ReLU 激活層以節省記憶體空間。
        self.relu = nn.ReLU(inplace=True)
    # 定義前向傳播方法依序執行卷積與非線性激活。
    def forward(self, x: Tensor) -> Tensor:
        # 將輸入張量送入二維卷積層以萃取局部特徵。
        x = self.conv(x)
        # 對卷積結果套用 ReLU 激活函式以引入非線性轉換。
        x = self.relu(x)
        # 回傳經過卷積與激活處理後的特徵張量。
        return x


# 定義包含四條平行多尺度特徵擷取路徑的 Inception 模組類別。
class Inception(nn.Module):

    # 定義初始化方法並建立三條卷積分支與一條最大池化分支。
    def __init__(
        self,
        # 指定輸入特徵圖的通道數量。
        in_channels: int,
        # 指定第一分支 1x1 卷積的輸出通道數。
        ch1x1: int,
        # 指定第二分支 3x3 卷積前置降維的輸出通道數。
        ch3x3_reduce: int,
        # 指定第二分支 3x3 卷積的最終輸出通道數。
        ch3x3: int,
        # 指定第三分支 5x5 卷積前置降維的輸出通道數。
        ch5x5_reduce: int,
        # 指定第三分支 5x5 卷積的最終輸出通道數。
        ch5x5: int,
        # 指定第四分支最大池化後 1x1 投影卷積的輸出通道數。
        pool_proj: int,
    ) -> None:
        # 呼叫父類別初始化方法以註冊子網路層。
        super().__init__()
        # 建立僅包含單一 1x1 卷積的第一條特徵分支。
        self.branch1 = BasicConv2d(
            # 傳入模組的輸入通道數。
            in_channels=in_channels,
            # 設定第一分支的輸出通道數。
            out_channels=ch1x1,
            # 設定卷積核大小為 1。
            kernel_size=1,
            # 設定卷積步幅為 1。
            stride=1,
            # 設定不進行邊緣補零。
            padding=0,
        )

        # 建立先以 1x1 降維再執行 3x3 卷積的第二條特徵分支。
        self.branch2 = nn.Sequential(
            # 建立用於降低通道維度以減少計算量的 1x1 卷積層。
            BasicConv2d(
                # 傳入模組的輸入通道數。
                in_channels=in_channels,
                # 設定降維後的輸出通道數。
                out_channels=ch3x3_reduce,
                # 設定卷積核大小為 1。
                kernel_size=1,
                # 設定卷積步幅為 1。
                stride=1,
                # 設定不進行邊緣補零。
                padding=0,
            ),
            # 建立擷取中等感受野特徵的 3x3 卷積層。
            BasicConv2d(
                # 接收前一層降維後的通道數。
                in_channels=ch3x3_reduce,
                # 設定第二分支最終輸出通道數。
                out_channels=ch3x3,
                # 設定卷積核大小為 3。
                kernel_size=3,
                # 設定卷積步幅為 1。
                stride=1,
                # 設定補零寬度為 1 以維持空間解析度不變。
                padding=1,
            ),
        )

        # 建立先以 1x1 降維再執行 5x5 卷積的第三條特徵分支。
        self.branch3 = nn.Sequential(
            # 建立用於降低通道維度的前置 1x1 卷積層。
            BasicConv2d(
                # 傳入模組的輸入通道數。
                in_channels=in_channels,
                # 設定降維後的輸出通道數。
                out_channels=ch5x5_reduce,
                # 設定卷積核大小為 1。
                kernel_size=1,
                # 設定卷積步幅為 1。
                stride=1,
                # 設定不進行邊緣補零。
                padding=0,
            ),
            # 建立擷取較大感受野特徵的 5x5 卷積層。
            BasicConv2d(
                # 接收前一層降維後的通道數。
                in_channels=ch5x5_reduce,
                # 設定第三分支最終輸出通道數。
                out_channels=ch5x5,
                # 設定卷積核大小為 5。
                kernel_size=5,
                # 設定卷積步幅為 1。
                stride=1,
                # 設定補零寬度為 2 以維持空間解析度不變。
                padding=2,
            ),
        )

        # 建立先執行 3x3 最大池化再以 1x1 卷積調整通道的第四條分支。
        self.branch4 = nn.Sequential(
            # 建立步幅為 1 的 3x3 最大池化層並啟用向上取整模式。
            nn.MaxPool2d(
                # 設定池化視窗大小為 3。
                kernel_size=3,
                # 設定池化滑動步幅為 1 以維持特徵圖尺寸。
                stride=1,
                # 設定補零寬度為 1。
                padding=1,
                # 啟用向上取整以確保奇數尺寸邊界計算一致。
                ceil_mode=True,
            ),
            # 建立緊接在池化層後方的 1x1 投影卷積層。
            BasicConv2d(
                # 傳入模組的輸入通道數。
                in_channels=in_channels,
                # 設定池化分支最終投影的輸出通道數。
                out_channels=pool_proj,
                # 設定卷積核大小為 1。
                kernel_size=1,
                # 設定卷積步幅為 1。
                stride=1,
                # 設定不進行邊緣補零。
                padding=0,
            ),
        )

    # 定義前向傳播方法平行計算四條分支並沿通道維度合併。
    def forward(self, x: Tensor) -> Tensor:
        # 計算第一條 1x1 卷積分支的輸出特徵。
        branch1_output = self.branch1(x)
        # 計算第二條 3x3 卷積分支的輸出特徵。
        branch2_output = self.branch2(x)
        # 計算第三條 5x5 卷積分支的輸出特徵。
        branch3_output = self.branch3(x)
        # 計算第四條最大池化投影分支的輸出特徵。
        branch4_output = self.branch4(x)

        # 沿著通道維度將四條分支的輸出張量串接為單一張量。
        output = torch.cat(
            [
                # 放入第一分支輸出張量。
                branch1_output,
                # 放入第二分支輸出張量。
                branch2_output,
                # 放入第三分支輸出張量。
                branch3_output,
                # 放入第四分支輸出張量。
                branch4_output,
            ],
            # 指定沿著第一維度即通道維度進行拼接。
            dim=1,
        )

        # 回傳合併多尺度特徵後的輸出張量。
        return output


# 定義擷取彩色影像特徵直到 Inception 4c 層為止的 GoogLeNet 模型類別。
class RGBGoogLeNetModel(nn.Module):
    # 類別文件字串說明網路架構截斷位置與輸入輸出張量維度規格。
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

    # 定義初始化方法並依序建構前段卷積層與各階段 Inception 模組。
    def __init__(self, freeze_backbone: bool = False) -> None:
        # 呼叫父類別建構子完成神經網路模組初始化。
        super().__init__()


        # 建立第一層步幅為 2 的 7x7 卷積層以將三通道影像轉為 64 通道特徵。
        self.conv1 = BasicConv2d(
            # 設定輸入通道數為三原色影像的 3 個通道。
            in_channels=3,
            # 設定第一層輸出通道數為 64。
            out_channels=64,
            # 設定大尺寸卷積核為 7。
            kernel_size=7,
            # 設定步幅為 2 以進行第一次空間降採樣。
            stride=2,
            # 設定補零寬度為 3 以保持降採樣比例對齊。
            padding=3,
        )

        # 建立第一層 3x3 最大池化層以進一步將空間解析度減半。
        self.maxpool1 = nn.MaxPool2d(
            # 設定池化視窗大小為 3。
            kernel_size=3,
            # 設定池化滑動步幅為 2。
            stride=2,
            # 啟用向上取整模式處理邊界尺寸。
            ceil_mode=True,
        )

        # 建立第一層局部反應正規化層以增強跨通道特徵競爭抑制效果。
        self.lrn1 = nn.LocalResponseNorm(
            # 設定相鄰通道正規化視窗大小為 5。
            size=5,
            # 設定正規化縮放係數 alpha 為 0.0001。
            alpha=0.0001,
            # 設定正規化指數係數 beta 為 0.75。
            beta=0.75,
            # 設定正規化偏移常數 k 為 2.0。
            k=2.0,
        )

        # 建立第二層 1x1 卷積層以進行跨通道特徵線性組合。
        self.conv2 = BasicConv2d(
            # 接收前一層的 64 個特徵通道。
            in_channels=64,
            # 維持輸出通道數為 64。
            out_channels=64,
            # 設定卷積核大小為 1。
            kernel_size=1,
            # 設定卷積步幅為 1。
            stride=1,
            # 設定不進行邊緣補零。
            padding=0,
        )

        # 建立第三層 3x3 卷積層將通道數從 64 擴增至 192。
        self.conv3 = BasicConv2d(
            # 接收前一層的 64 個特徵通道。
            in_channels=64,
            # 將輸出通道數擴增至 192。
            out_channels=192,
            # 設定卷積核大小為 3。
            kernel_size=3,
            # 設定卷積步幅為 1。
            stride=1,
            # 設定補零寬度為 1 以維持空間解析度不變。
            padding=1,
        )

        # 建立第二層局部反應正規化層對 192 個通道進行正規化。
        self.lrn2 = nn.LocalResponseNorm(
            # 設定相鄰通道正規化視窗大小為 5。
            size=5,
            # 設定正規化縮放係數 alpha 為 0.0001。
            alpha=0.0001,
            # 設定正規化指數係數 beta 為 0.75。
            beta=0.75,
            # 設定正規化偏移常數 k 為 2.0。
            k=2.0,
        )

        # 建立第二層 3x3 最大池化層再次縮小特徵圖的寬高尺寸。
        self.maxpool2 = nn.MaxPool2d(
            # 設定池化視窗大小為 3。
            kernel_size=3,
            # 設定池化滑動步幅為 2。
            stride=2,
            # 啟用向上取整模式處理奇數邊界。
            ceil_mode=True,
        )

        # 建立 Inception 3a 模組將 192 通道擴增為 256 通道的多尺度特徵。
        self.inception3a = Inception(
            # 接收前一層輸出的 192 個通道。
            in_channels=192,
            # 設定 1x1 分支輸出 64 個通道。
            ch1x1=64,
            # 設定 3x3 分支前置降維至 96 個通道。
            ch3x3_reduce=96,
            # 設定 3x3 分支輸出 128 個通道。
            ch3x3=128,
            # 設定 5x5 分支前置降維至 16 個通道。
            ch5x5_reduce=16,
            # 設定 5x5 分支輸出 32 個通道。
            ch5x5=32,
            # 設定池化分支投影輸出 32 個通道。
            pool_proj=32,
        )

        # 建立 Inception 3b 模組將 256 通道擴增為 480 通道的多尺度特徵。
        self.inception3b = Inception(
            # 接收 Inception 3a 輸出的 256 個通道。
            in_channels=256,
            # 設定 1x1 分支輸出 128 個通道。
            ch1x1=128,
            # 設定 3x3 分支前置降維至 128 個通道。
            ch3x3_reduce=128,
            # 設定 3x3 分支輸出 192 個通道。
            ch3x3=192,
            # 設定 5x5 分支前置降維至 32 個通道。
            ch5x5_reduce=32,
            # 設定 5x5 分支輸出 96 個通道。
            ch5x5=96,
            # 設定池化分支投影輸出 64 個通道。
            pool_proj=64,
        )

        # 建立第三層 3x3 最大池化層將空間解析度縮減為原圖的十六分之一。
        self.maxpool3 = nn.MaxPool2d(
            # 設定池化視窗大小為 3。
            kernel_size=3,
            # 設定池化滑動步幅為 2。
            stride=2,
            # 啟用向上取整模式處理邊界尺寸。
            ceil_mode=True,
        )

        # 建立 Inception 4a 模組將 480 通道轉換為 512 通道的高層特徵。
        self.inception4a = Inception(
            # 接收前一層輸出的 480 個通道。
            in_channels=480,
            # 設定 1x1 分支輸出 192 個通道。
            ch1x1=192,
            # 設定 3x3 分支前置降維至 96 個通道。
            ch3x3_reduce=96,
            # 設定 3x3 分支輸出 208 個通道。
            ch3x3=208,
            # 設定 5x5 分支前置降維至 16 個通道。
            ch5x5_reduce=16,
            # 設定 5x5 分支輸出 48 個通道。
            ch5x5=48,
            # 設定池化分支投影輸出 64 個通道。
            pool_proj=64,
        )

        # 建立 Inception 4b 模組重新整合特徵並維持 512 個輸出通道。
        self.inception4b = Inception(
            # 接收 Inception 4a 輸出的 512 個通道。
            in_channels=512,
            # 設定 1x1 分支輸出 160 個通道。
            ch1x1=160,
            # 設定 3x3 分支前置降維至 112 個通道。
            ch3x3_reduce=112,
            # 設定 3x3 分支輸出 224 個通道。
            ch3x3=224,
            # 設定 5x5 分支前置降維至 24 個通道。
            ch5x5_reduce=24,
            # 設定 5x5 分支輸出 64 個通道。
            ch5x5=64,
            # 設定池化分支投影輸出 64 個通道。
            pool_proj=64,
        )

        # 建立 Inception 4c 模組輸出最終供多流融合使用的 512 通道特徵圖。
        self.inception4c = Inception(
            # 接收 Inception 4b 輸出的 512 個通道。
            in_channels=512,
            # 設定 1x1 分支輸出 128 個通道。
            ch1x1=128,
            # 設定 3x3 分支前置降維至 128 個通道。
            ch3x3_reduce=128,
            # 設定 3x3 分支輸出 256 個通道。
            ch3x3=256,
            # 設定 5x5 分支前置降維至 24 個通道。
            ch5x5_reduce=24,
            # 設定 5x5 分支輸出 64 個通道。
            ch5x5=64,
            # 設定池化分支投影輸出 64 個通道。
            pool_proj=64,
        )

        # 呼叫內部權重初始化方法設定卷積層初始參數。
        self._initialize_weights()

        # 若指定凍結骨幹網路則停用所有模型參數的梯度更新。
        if freeze_backbone:
            # 呼叫凍結方法鎖定模型權重。
            self.freeze()

    # 定義使用 Kaiming 常態分佈初始化所有二維卷積層權重的方法。
    def _initialize_weights(self) -> None:
        # 方法文件字串說明採用適用於 ReLU 激活函數的初始化策略。
        """
        使用 Kaiming Normal 初始化卷積層。

        注意：
        目前模型未載入 ImageNet 預訓練權重。
        """
        # 遞迴走訪模型中的所有子模組。
        for module in self.modules():
            # 判斷目前模組是否為二維卷積層實例。
            if isinstance(module, nn.Conv2d):
                # 針對 ReLU 激活函式以輸出扇出模式初始化卷積核權重。
                nn.init.kaiming_normal_(
                    # 傳入卷積層的權重張量。
                    module.weight,
                    # 指定依據輸出通道數計算變異數。
                    mode="fan_out",
                    # 指定後續搭配的非線性激活函式為 ReLU。
                    nonlinearity="relu",
                )

                # 若該卷積層包含偏差項參數則將其初始化為零。
                if module.bias is not None:
                    # 將偏差張量所有元素填滿常數零。
                    nn.init.constant_(module.bias, 0)

    # 定義凍結模型所有參數使其不參與反向傳播梯度計算的方法。
    def freeze(self) -> None:
        # 方法文件字串說明此方法會鎖定網路中的所有參數。
        """
        凍結所有參數。
        """
        # 逐一走訪模型中的每一個可學習參數張量。
        for parameter in self.parameters():
            # 將參數的梯度計算需求旗標設為 False。
            parameter.requires_grad = False

    # 定義解除模型所有參數凍結使其恢復參與訓練更新的方法。
    def unfreeze(self) -> None:
        # 方法文件字串說明此方法會重新開啟所有參數的梯度更新。
        """
        解除所有參數凍結。
        """
        # 逐一走訪模型中的每一個可學習參數張量。
        for parameter in self.parameters():
            # 將參數的梯度計算需求旗標設為 True。
            parameter.requires_grad = True

    # 定義前向傳播方法依序通過各網路層並輸出 Inception 4c 特徵圖。
    def forward(self, x: Tensor) -> Tensor:
        # 方法文件字串說明正向傳播最終回傳 Inception 4c 特徵圖。
        """
        正向傳播。

        輸出：
            Inception 4c feature maps
        """

        # 執行第一層 7x7 卷積與 ReLU 運算。
        x = self.conv1(x)
        # 執行第一層最大池化降低空間解析度。
        x = self.maxpool1(x)
        # 執行第一層局部反應正規化。
        x = self.lrn1(x)

        # 執行第二層 1x1 卷積與 ReLU 運算。
        x = self.conv2(x)
        # 執行第三層 3x3 卷積與 ReLU 運算。
        x = self.conv3(x)
        # 執行第二層局部反應正規化。
        x = self.lrn2(x)
        # 執行第二層最大池化降低空間解析度。
        x = self.maxpool2(x)

        # 通過 Inception 3a 模組進行多尺度特徵提取。
        x = self.inception3a(x)
        # 通過 Inception 3b 模組進行多尺度特徵提取。
        x = self.inception3b(x)

        # 執行第三層最大池化縮小特徵圖寬高。
        x = self.maxpool3(x)

        # 通過 Inception 4a 模組提取深層語意特徵。
        x = self.inception4a(x)
        # 通過 Inception 4b 模組提取深層語意特徵。
        x = self.inception4b(x)
        # 通過 Inception 4c 模組產生最終輸出特徵圖。
        x = self.inception4c(x)

        # 回傳 Inception 4c 輸出的特徵圖張量。
        return x

    # 定義執行前向傳播並同時記錄各網路層輸出張量形狀的除錯方法。
    def forward_with_shapes(
        self,
        # 接收輸入的影像張量。
        x: Tensor,
    ) -> Tuple[Tensor, dict]:
        # 方法文件字串說明此方法除了輸出特徵圖外亦回傳各層維度字典。
        """
        除了執行 forward，亦記錄每個階段的 Tensor shape。

        用途：
- 檢查網路尺寸
- 製作簡報
- 找出尺寸錯誤
        """
        # 初始化形狀記錄字典並存入輸入張量的維度元組。
        shapes = {
            # 記錄原始輸入影像的張量形狀。
            "input": tuple(x.shape)
        }

        # 執行第一層卷積運算。
        x = self.conv1(x)
        # 記錄 conv1 層輸出的張量形狀。
        shapes["conv1"] = tuple(x.shape)

        # 執行第一層最大池化運算。
        x = self.maxpool1(x)
        # 記錄 maxpool1 層輸出的張量形狀。
        shapes["maxpool1"] = tuple(x.shape)

        # 執行第一層局部反應正規化運算。
        x = self.lrn1(x)
        # 記錄 lrn1 層輸出的張量形狀。
        shapes["lrn1"] = tuple(x.shape)

        # 執行第二層 1x1 卷積運算。
        x = self.conv2(x)
        # 記錄 conv2_1x1 層輸出的張量形狀。
        shapes["conv2_1x1"] = tuple(x.shape)

        # 執行第三層 3x3 卷積運算。
        x = self.conv3(x)
        # 記錄 conv3_3x3 層輸出的張量形狀。
        shapes["conv3_3x3"] = tuple(x.shape)

        # 執行第二層局部反應正規化運算。
        x = self.lrn2(x)
        # 記錄 lrn2 層輸出的張量形狀。
        shapes["lrn2"] = tuple(x.shape)

        # 執行第二層最大池化運算。
        x = self.maxpool2(x)
        # 記錄 maxpool2 層輸出的張量形狀。
        shapes["maxpool2"] = tuple(x.shape)

        # 執行 Inception 3a 模組運算。
        x = self.inception3a(x)
        # 記錄 inception3a 模組輸出的張量形狀。
        shapes["inception3a"] = tuple(x.shape)

        # 執行 Inception 3b 模組運算。
        x = self.inception3b(x)
        # 記錄 inception3b 模組輸出的張量形狀。
        shapes["inception3b"] = tuple(x.shape)

        # 執行第三層最大池化運算。
        x = self.maxpool3(x)
        # 記錄 maxpool3 層輸出的張量形狀。
        shapes["maxpool3"] = tuple(x.shape)

        # 執行 Inception 4a 模組運算。
        x = self.inception4a(x)
        # 記錄 inception4a 模組輸出的張量形狀。
        shapes["inception4a"] = tuple(x.shape)

        # 執行 Inception 4b 模組運算。
        x = self.inception4b(x)
        # 記錄 inception4b 模組輸出的張量形狀。
        shapes["inception4b"] = tuple(x.shape)

        # 執行 Inception 4c 模組運算。
        x = self.inception4c(x)
        # 記錄 inception4c 模組輸出的張量形狀。
        shapes["inception4c"] = tuple(x.shape)

        # 回傳最終特徵圖張量與包含各階段張量形狀的字典。
        return x, shapes


# 判斷當前腳本是否作為主程式直接執行以進行尺寸測試。
if __name__ == "__main__":
    # 根據系統是否支援 CUDA 自動選擇 GPU 或 CPU 運算裝置。
    device = torch.device(
        # 若 CUDA 可用則回傳 cuda 否則回傳 cpu。
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 印出目前測試所使用的硬體運算裝置名稱。
    print(f"使用裝置：{device}")

    # 實例化不凍結骨幹權重的模型並搬移至指定運算裝置。
    model = RGBGoogLeNetModel(
        # 設定不凍結任何模型參數。
        freeze_backbone=False
    ).to(device)

    # 將模型切換為評估模式以停用訓練專用行為。
    model.eval()

    # 建立符合實際輸入規格的隨機高斯雜訊測試張量。
    test_input = torch.randn(
        # 設定批次大小為 1。
        1,
        # 設定影像通道數為 3。
        3,
        # 設定影像高度為 2048 像素。
        2048,
        # 設定影像寬度為 2448 像素。
        2448,
        # 將測試張量配置於與模型相同的運算裝置上。
        device=device,
    )

    # 關閉梯度計算以執行快速推論並記錄各層張量維度。
    with torch.inference_mode():
        # 執行帶形狀記錄的前向傳播並取得輸出與各層維度字典。
        test_output, shape_records = model.forward_with_shapes(
            # 傳入模擬影像的測試張量。
            test_input
        )

    # 印出各網路階段張量形狀列表的標題。
    print("\n各階段 Tensor shape：")

    # 依序走訪形狀記錄字典中的每一層名稱與對應維度元組。
    for layer_name, layer_shape in shape_records.items():
        # 格式化對齊並印出網路層名稱與其輸出張量形狀。
        print(f"{layer_name:15s}: {layer_shape}")

    # 定義模型最終輸出的預期張量形狀元組。
    expected_shape = (1, 512, 128, 153)

    # 印出預期的最終輸出張量形狀。
    print("\n預期輸出：", expected_shape)
    # 印出實際計算得到的最終輸出張量形狀。
    print("實際輸出：", tuple(test_output.shape))

    # 斷言實際輸出張量形狀必須與預期形狀完全一致否則拋出錯誤。
    assert tuple(test_output.shape) == expected_shape, (
        # 組合尺寸不符的錯誤標題訊息。
        "RGBGoogLeNetModel 輸出尺寸不符。\n"
        # 附上預期的張量形狀資訊。
        f"預期：{expected_shape}\n"
        # 附上實際的張量形狀資訊。
        f"實際：{tuple(test_output.shape)}"
    )

    # 若斷言通過則印出尺寸驗證成功的確認訊息。
    print("\n尺寸驗證成功。")