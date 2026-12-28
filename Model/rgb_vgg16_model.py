# 引用PyTorch套件，包含數學運算以及建立深度學習的函式庫。
import torch
# 引用Pytorch套件的神經網絡模組，例如nn.Conv2d、nn.ReLU、nn.MaxPool2d等。
import torch.nn as nn

# 以 VGG16 的五個卷積區塊擷取彩色影像特徵。
class RGBVGG16Model(nn.Module):
    # 建立卷積骨幹並依設定決定是否凍結參數。
    def __init__(self, pretrained=False, freeze_backbone=False):
        # Python繼承語法：使PyTorch將底層設定好，才能疊加自定義的神經網路。
        super().__init__()
        # 防止機制：本模型為自定義神經網路，無法載入預訓練模型。
        if pretrained:
            raise ValueError(
                "此版本不使用 torchvision,因此不支援 pretrained=True。"
            )

        # 第一個區塊輸出 64 個通道並將長寬減半。
        self.block1 = nn.Sequential(
            # 以 3×3 卷積將 3 個輸入通道映射至 64 個輸出通道。
            nn.Conv2d(3, 64, 3, padding=1),
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True), 
            # 以 3×3 卷積將 64 個輸入通道映射至 64 個輸出通道。
            nn.Conv2d(64, 64, 3, padding=1),
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 在每個 2×2 區域取最大值並將長寬減半。
            nn.MaxPool2d(2, 2)
        )
        # 第二個區塊輸出 128 個通道並將長寬縮至原圖的四分之一。
        self.block2 = nn.Sequential(
            # 以 3×3 卷積將 64 個輸入通道映射至 128 個輸出通道。
            nn.Conv2d(64, 128, 3, padding=1),   
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 以 3×3 卷積將 128 個輸入通道映射至 128 個輸出通道。
            nn.Conv2d(128, 128, 3, padding=1),  
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 在每個 2×2 區域取最大值並將長寬減半。
            nn.MaxPool2d(2, 2)                  
        )

        # 第三個區塊輸出 256 個通道並將長寬縮至原圖的八分之一。
        self.block3 = nn.Sequential(
            # 以 3×3 卷積將 128 個輸入通道映射至 256 個輸出通道。
            nn.Conv2d(128, 256, 3, padding=1), 
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 以 3×3 卷積將 256 個輸入通道映射至 256 個輸出通道。
            nn.Conv2d(256, 256, 3, padding=1),
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 以 3×3 卷積將 256 個輸入通道映射至 256 個輸出通道。
            nn.Conv2d(256, 256, 3, padding=1),
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 在每個 2×2 區域取最大值並將長寬減半。
            nn.MaxPool2d(2, 2)                  
        )
        # 第四個區塊輸出 512 個通道並將長寬縮至原圖的十六分之一。
        self.block4 = nn.Sequential(
            # 以 3×3 卷積將 256 個輸入通道映射至 512 個輸出通道。
            nn.Conv2d(256, 512, 3, padding=1),  
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 以 3×3 卷積將 512 個輸入通道映射至 512 個輸出通道。
            nn.Conv2d(512, 512, 3, padding=1),
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 以 3×3 卷積將 512 個輸入通道映射至 512 個輸出通道。
            nn.Conv2d(512, 512, 3, padding=1),
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 在每個 2×2 區域取最大值並將長寬減半。
            nn.MaxPool2d(2, 2) 
        )

        # 第五個區塊保留空間尺寸並輸出 512 個通道。
        self.block5 = nn.Sequential(
            # 以 3×3 卷積將 512 個輸入通道映射至 512 個輸出通道。
            nn.Conv2d(512, 512, 3, padding=1),
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 以 3×3 卷積將 512 個輸入通道映射至 512 個輸出通道。
            nn.Conv2d(512, 512, 3, padding=1),
            # 以原地 ReLU 運算將負值歸零並保留正值。
            nn.ReLU(inplace=True),
            # 以 3×3 卷積將 512 個輸入通道映射至 512 個輸出通道。
            nn.Conv2d(512, 512, 3, padding=1)
        )
        # 自定義函數，給予神經網路初始傳導值。
        self._initialize_weights()
        # freeze_backbone為True代表「凍結骨幹網路」。
        if freeze_backbone:
            # 將所有參數的 requires_grad 設為 False，讓 backbone 只作為固定特徵萃取器，不參與反向傳播更新。
            self.freeze()
    # Kaiming 初始化搭配 mode="fan_out"：確保反向傳播時，梯度的變異數能維持穩定。
    def _initialize_weights(self):
        # 逐一檢查模型內的子模組。
        for module in self.modules():
            # 因為 ReLU 或 MaxPool 沒有需要學習的權重，所以只針對 Conv2d 處理。
            if isinstance(module, nn.Conv2d):
                # 以 Kaiming 常態分布初始化卷積權重。
                nn.init.kaiming_normal_(
                    # 指定要初始化的卷積權重。
                    module.weight,
                    # fan_out: 基於「輸出通道數」來維持反向傳播時梯度的變異數穩定。
                    mode="fan_out",
                    # 根據 ReLU 的特性調整初始化權重的尺度。
                    nonlinearity="relu"
                )
                # 若該卷積層具有偏差值，則在訓練初始階段將其數值全部設為 0。
                if module.bias is not None:
                    # 確保模型初期的特徵萃取純粹由權重 與輸入 決定，不帶有預設的偏移干擾。
                    nn.init.constant_(module.bias, 0)

    # 停用所有骨幹參數的梯度計算。
    def freeze(self):
        """
        數學意義:requires_grad = False
        → 反向傳播時不計算 ∂L/∂W,梯度不流入這些參數
        → optimizer.step() 時 W 完全不更新(W_new = W_old)
        用途:把 backbone 當固定的特徵萃取器 f(x),只訓練後面的頭
        """
        for param in self.parameters():
            param.requires_grad = False

    # 恢復所有骨幹參數的梯度計算。
    def unfreeze(self):
        """恢復 ∂L/∂W 的計算,參數重新參與梯度下降更新"""
        for param in self.parameters():
            param.requires_grad = True

    # 依序擷取五個卷積區塊的特徵。
    def forward(self, x):
        """
        整條前向傳播 = 函數合成:
            f(x) = block5( block4( block3( block2( block1(x) ))))

        尺寸流(以 224×224 輸入為例):
            x: (B,   3, 224, 224)
        """
        # 經過兩次卷積與池化後取得 64 通道特徵。
        x = self.block1(x)
        # 將通道數增加至 128 並再次縮小特徵圖。
        x = self.block2(x)
        # 透過三次卷積與池化取得 256 通道特徵。
        x = self.block3(x)
        # 將特徵圖縮至原圖長寬的十六分之一。
        x = self.block4(x)
        # 保留最後一層卷積的輸出供後續融合。
        x = self.block5(x)

        # 印出完整的輸出張量形狀。
        print("Shape :", x.shape)
        # 印出特徵通道數。
        print("Channel :", x.shape[1])
        # 印出特徵圖高度。
        print("Height :", x.shape[2])
        # 印出特徵圖寬度。
        print("Width :", x.shape[3])
        return x