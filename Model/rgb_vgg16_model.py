# 引用PyTorch套件，包含數學運算以及建立深度學習的函式庫
import torch
# 引用Pytorch套件的神經網絡模組，例如nn.Conv2d、nn.ReLU、nn.MaxPool2d等
import torch.nn as nn

# 宣告RGBVGG16Model類別，後續註解簡稱模型(nn.Module)繼承PyTorch神經網路並追蹤模型所有權重和梯度，不必自行計算微積分
class RGBVGG16Model(nn.Module):
# 在主程式呼叫模型，第一步就是跑這裡。self代表「模型本身」，模型內的變數都要加 self.XX；pretrained=False：預設「不」使用別人訓練好的權重；freeze_backbone=False：預設「不」凍結骨幹網路，代表模型都要參與訓練更新
    def __init__(self, pretrained=False, freeze_backbone=False):
        # Python繼承語法：使PyTorch將底層設定好，才能疊加自定義的神經網路
        super().__init__()
        # 防止機制：本模型為自定義神經網路，無法載入預訓練模型。
        if pretrained:
            raise ValueError(
                "此版本不使用 torchvision,因此不支援 pretrained=True。"
            )

        # block1:最後輸出(通道數64,1/2width,1/2height)可將nn.Sequential想像為「輸送帶」。定義完後變數 x 只要放上輸送帶，就會自動從頭走到尾，不需以迴圈一步步呼叫。
        self.block1 = nn.Sequential(
            # 第一層二維捲積：輸入通道數3；輸出通道數64；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(3, 64, 3, padding=1),
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True), 
            # 第二層二維捲積：：輸入通道數64；輸出通道數64；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(64, 64, 3, padding=1),
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 最大池化層:filter size為2*2，挑選數值最大的特徵；Stride為2，最終結果解析度為原本的一半；padding預設為0，在此省略
            nn.MaxPool2d(2, 2)
        )
        # block2:最後輸出(通道數128,1/4width,1/4height)
        self.block2 = nn.Sequential(
            # 第一層二維捲積：輸入通道數64；輸出通道數128；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(64, 128, 3, padding=1),   
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 第一層二維捲積：輸入通道數128；輸出通道數128；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(128, 128, 3, padding=1),  
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 最大池化層:filter size為2*2，挑選數值最大的特徵；Stride為2，最終結果解析度為原本的一半；padding預設為0，在此省略
            nn.MaxPool2d(2, 2)                  
        )

        # block3:最後輸出(通道數256,1/8width,1/8height)
        self.block3 = nn.Sequential(
            # 第一層二維捲積：輸入通道數128；輸出通道數256；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(128, 256, 3, padding=1), 
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 第二層二維捲積：輸入通道數256；輸出通道數256；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(256, 256, 3, padding=1),
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 第三層二維捲積：輸入通道數256；輸出通道數256；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(256, 256, 3, padding=1),
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 最大池化層:filter size為2*2，挑選數值最大的特徵；Stride為2，最終結果解析度為原本的一半；padding預設為0，在此省略
            nn.MaxPool2d(2, 2)                  
        )
        # block4:最後輸出(通道數512,1/16width,1/16height)
        self.block4 = nn.Sequential(
            # 第一層二維捲積：輸入通道數256；輸出通道數512；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(256, 512, 3, padding=1),  
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 第二層二維捲積：輸入通道數512；輸出通道數512；kernel size為3*3；padding為1；stride預設值為1，在此省略  
            nn.Conv2d(512, 512, 3, padding=1),
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 第三層二維捲積：輸入通道數512；輸出通道數512；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(512, 512, 3, padding=1),
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 最大池化層:filter size為2*2，挑選數值最大的特徵；Stride為2，最終結果解析度為原本的一半；padding預設為0，在此省略
            nn.MaxPool2d(2, 2) 
        )

        # block5:最後輸出(通道數512,1/16width,1/16height)
        self.block5 = nn.Sequential(
            # 第一層二維捲積：輸入通道數512；輸出通道數512；kernel size為3*3；padding為1；stride預設值為1，在此省略
            nn.Conv2d(512, 512, 3, padding=1),
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 第二層二維捲積：輸入通道數512；輸出通道數512；kernel size為3*3；padding為1；stride預設值為1，在此省略  
            nn.Conv2d(512, 512, 3, padding=1),
            # 非線性轉換，輸入值小於0，則輸出0；輸入值大於或等於0，則輸出該值。inplace=True代表「直接在原本的記憶體位置修改數據」，不額外創造新的變數，節省 GPU 的 VRAM。
            nn.ReLU(inplace=True),
            # 第三層二維捲積：輸入通道數512；輸出通道數512；kernel size為3*3；padding為1；stride預設值為1，在此省略  
            nn.Conv2d(512, 512, 3, padding=1)
        )
        # 自定義函數，給予神經網路初始傳導值
        self._initialize_weights()
        # freeze_backbone為True代表「凍結骨幹網路」
        if freeze_backbone:
            # 將所有參數的 requires_grad 設為 False，讓 backbone 只作為固定特徵萃取器，不參與反向傳播更新。
            self.freeze()
    # Kaiming 初始化搭配 mode="fan_out"：確保反向傳播時，梯度的變異數能維持穩定
    def _initialize_weights(self):
        # 從self.modules尋找是是 Conv2d
        for module in self.modules():
            # 因為 ReLU 或 MaxPool 沒有需要學習的權重，所以只針對 Conv2d 處理
            if isinstance(module, nn.Conv2d):
                # 對卷積層的權重 (module.weight) 進行 Kaiming 常態分佈初始化
                nn.init.kaiming_normal_(
                    # 自定義權重
                    module.weight,
                    # fan_out: 基於「輸出通道數」來維持反向傳播時梯度的變異數穩定
                    mode="fan_out",
                    # relu: 自動套用數學補償係數 (√2)，彌補 ReLU 造成一半訊號(負數)消失的衰減
                    nonlinearity="relu"
                )
                # 若該卷積層具有偏差值 (bias)，則在訓練初始階段將其數值全部設為 0
                if module.bias is not None:
                    # 確保模型初期的特徵萃取純粹由權重 (W) 與輸入 (x) 決定，不帶有預設的偏移干擾
                    nn.init.constant_(module.bias, 0)

    def freeze(self):
        """
        數學意義:requires_grad = False
        → 反向傳播時不計算 ∂L/∂W,梯度不流入這些參數
        → optimizer.step() 時 W 完全不更新(W_new = W_old)
        用途:把 backbone 當固定的特徵萃取器 f(x),只訓練後面的頭
        """
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self):
        """恢復 ∂L/∂W 的計算,參數重新參與梯度下降更新"""
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x):
        """
        整條前向傳播 = 函數合成:
            f(x) = block5( block4( block3( block2( block1(x) ))))

        尺寸流(以 224×224 輸入為例):
            x: (B,   3, 224, 224)
        """
        x = self.block1(x)   # → (B,  64, 112, 112)  卷積×2 + pool
        x = self.block2(x)   # → (B, 128,  56,  56)  卷積×2 + pool
        x = self.block3(x)   # → (B, 256,  28,  28)  卷積×3 + pool
        x = self.block4(x)   # → (B, 512,  14,  14)  卷積×3 + pool
        x = self.block5(x)   # → (B, 512,  14,  14)  卷積×3,無 pool、無 ReLU

        # 驗證輸出張量的四個維度 (Batch, Channel, Height, Width)
        print("Shape :", x.shape)       # 完整形狀
        print("Channel :", x.shape[1])  # 512
        print("Height :", x.shape[2])   # H/16
        print("Width :", x.shape[3])    # W/16
        return x