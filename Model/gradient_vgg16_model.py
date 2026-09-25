from Model.rgb_vgg16_model import RGBVGG16Model


class GradientVGG16Model(RGBVGG16Model):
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

    def __init__(
        self,
        pretrained=False,
        freeze_backbone=False,
    ):
        super().__init__(
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )