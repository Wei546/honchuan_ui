# 從 Model.rgb_vgg16_model 模組匯入彩色影像 VGG16 模型基底類別。
from Model.rgb_vgg16_model import RGBVGG16Model


# 定義繼承自 RGBVGG16Model 並專門處理梯度影像特徵的第三流模型類別。
class GradientVGG16Model(RGBVGG16Model):
    # 類別文件字串說明此模型沿用第一流架構並輸入三通道梯度影像。
    """
    第三流模型：

        Gradient Image
            ↓
        VGG16-like CNN
            ↓
        conv5_3 feature maps

    第三流的網路結構與第一流完全相同。

    唯一差異：
        第一流輸入 RGB 原始圖片；
        第三流輸入已完成的 Gradient 圖片。

    Gradient 圖片即使本身為灰階，
    MultiStreamModelManager 仍會以 PIL.convert("RGB")
    轉成三通道，因此輸入 Tensor 仍為：

        [B, 3, 2048, 2448]

    若 RGBVGG16Model 具有四次 MaxPooling，
    輸出約為：

        [B, 512, 128, 153]
    """

    # 定義初始化方法並將預訓練與凍結參數設定交由父類別處理。
    def __init__(
        self,
        # 設定是否載入預訓練權重預設為 False。
        pretrained=False,
        # 設定是否凍結骨幹網路參數預設為 False。
        freeze_backbone=False,
    ):
        # 呼叫父類別建構子以建立相同的 VGG16 卷積網路架構。
        super().__init__(
            # 傳入是否載入預訓練權重的布林參數。
            pretrained=pretrained,
            # 傳入是否凍結骨幹網路參數的布林參數。
            freeze_backbone=freeze_backbone,
        )