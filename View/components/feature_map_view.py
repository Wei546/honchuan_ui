# 引入 numpy 模組以進行數值運算
import numpy as np

# 自 PyQt5.QtCore 引入 Qt 核心常數
from PyQt5.QtCore import Qt
# 自 PyQt5.QtGui 引入 QImage 與 QPixmap 用於影像處理與顯示
from PyQt5.QtGui import (
    QImage,
    QPixmap,
)

# 自 PyQt5.QtWidgets 引入各式 UI 視窗元件
from PyQt5.QtWidgets import (
    QWidget,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QSpinBox,
)


# 定義特徵圖顯示區塊類別，繼承自 QWidget
class FeatureMapView(QWidget):
    # 多流研究專用 Feature Map 顯示區。
    # 不接收即時相機 frame。

    # 類別初始化方法
    def __init__(self):
        # 呼叫父類別 QWidget 的初始化方法
        super().__init__()

        # 初始化儲存當前特徵的字典
        self.current_features = {}
        # 初始化當前選擇的流金鑰 (stream_key) 為 None
        self.current_stream_key = None

        # 建立畫面所需的各項元件
        self.create_widgets()
        # 組裝並設定畫面的排版佈局
        self.build_layout()
        # 綁定視窗內部的觸發事件
        self.bind_internal_events()

    # 定義建立與實例化子元件的方法
    def create_widgets(self):
        # 實例化下拉式選單元件，用於選擇特徵來源
        self.source_combo = QComboBox()

        # 在下拉式選單加入第一流選項及其對應的 key
        self.source_combo.addItem(
            "第一流：RGB + VGG16",
            "rgb_vgg16",
        )

        # 在下拉式選單加入第二流選項及其對應的 key
        self.source_combo.addItem(
            "第二流：RGB + GoogLeNet",
            "rgb_googlenet",
        )

        # 在下拉式選單加入第三流選項及其對應的 key
        self.source_combo.addItem(
            "第三流：Gradient + VGG16",
            "gradient_vgg16",
        )

        # 在下拉式選單加入融合特徵選項及其對應的 key
        self.source_combo.addItem(
            "融合特徵",
            "fused_feature",
        )

        # 實例化數值微調框元件，用於選擇通道 (Channel)
        self.channel_spin = QSpinBox()
        # 預設將通道選擇範圍設為 0 到 0 (代表尚無資料)
        self.channel_spin.setRange(
            0,
            0,
        )

        # 實例化標籤元件，用於顯示特徵圖資訊
        self.info_label = QLabel(
            "尚未載入 Feature Maps"
        )

        # 實例化標籤元件，用於顯示實際的特徵圖影像
        self.image_label = QLabel(
            "請先執行特徵擷取"
        )

        # 將特徵圖標籤的文字或圖片設為置中對齊
        self.image_label.setAlignment(
            Qt.AlignCenter
        )

        # 設定特徵圖標籤的最小尺寸為 850x650
        self.image_label.setMinimumSize(
            850,
            650,
        )

        # 透過 QSS 設定特徵圖標籤的背景色、文字顏色與邊框樣式
        self.image_label.setStyleSheet("""
            QLabel {
                background-color: #111;
                color: white;
                border: 2px solid #333;
            }
        """)

    # 定義建構畫面排版佈局的方法
    def build_layout(self):
        # 建立根排版為垂直佈局
        root_layout = QVBoxLayout()
        # 建立控制列排版為水平佈局
        control_layout = QHBoxLayout()

        # 將「特徵來源」標籤加入控制列
        control_layout.addWidget(
            QLabel("特徵來源")
        )

        # 將來源選擇下拉選單加入控制列
        control_layout.addWidget(
            self.source_combo
        )

        # 將「通道」標籤加入控制列
        control_layout.addWidget(
            QLabel("通道")
        )

        # 將通道選擇微調框加入控制列
        control_layout.addWidget(
            self.channel_spin
        )

        # 在控制列右側加入彈性空間，使控制元件靠左對齊
        control_layout.addStretch()

        # 將控制列佈局加入根排版
        root_layout.addLayout(
            control_layout
        )

        # 將特徵圖資訊標籤加入根排版
        root_layout.addWidget(
            self.info_label
        )

        # 將特徵圖顯示標籤加入根排版，並設定 stretch=1 讓其填滿剩餘空間
        root_layout.addWidget(
            self.image_label,
            stretch=1,
        )

        # 將組裝好的根排版套用到此頁面 (QWidget)
        self.setLayout(
            root_layout
        )

    # 定義綁定內部元件事件的方法
    def bind_internal_events(self):
        # 當下拉選單的選項改變時，觸發更新當前特徵圖的方法
        self.source_combo.currentIndexChanged.connect(
            self.refresh_current_feature
        )

        # 當微調框的數值改變時 (即切換通道)，觸發更新當前特徵圖的方法
        self.channel_spin.valueChanged.connect(
            self.refresh_current_feature
        )

    # 定義接收並設定外部特徵資料的方法
    def set_features(self, features):
        # features 格式預期：
        # {
        #     "rgb_vgg16": Tensor[B,C,H,W],
        #     "rgb_googlenet": Tensor[B,C,H,W],
        #     "gradient_vgg16": Tensor[B,C,H,W],
        #     "fused_feature": Tensor[B,C,H,W],
        # }
        
        # 使用字典推導式過濾掉值為 None 的特徵，並存入 current_features
        self.current_features = {
            key: value
            for key, value in features.items()
            if value is not None
        }

        # 呼叫刷新方法，更新畫面上的特徵圖
        self.refresh_current_feature()

    # 定義刷新並顯示當前選擇特徵圖的方法
    def refresh_current_feature(self):
        # 取得當前下拉選單所選取的流金鑰 (如 'rgb_vgg16')
        stream_key = (
            self.source_combo.currentData()
        )

        # 若尚未選取，或該金鑰不存在於當前的特徵字典中
        if (
            not stream_key
            or stream_key
            not in self.current_features
        ):
            # 清空特徵圖標籤的圖片
            self.image_label.clear()

            # 顯示提示文字，告知特徵尚未產生
            self.image_label.setText(
                "此特徵尚未產生"
            )

            # 更新資訊標籤為尚無資料
            self.info_label.setText(
                "尚無特徵資料"
            )

            # 將通道選擇範圍重設為 0
            self.channel_spin.setRange(
                0,
                0,
            )

            # 提早結束該方法
            return

        # 根據金鑰從字典中取出對應的特徵張量 (Tensor)
        feature = self.current_features[
            stream_key
        ]

        # 將特徵從 GPU(如有)移至 CPU，轉為 float 型態並轉換成 NumPy 陣列
        feature_np = (
            feature.detach()
            .cpu()
            .float()
            .numpy()
        )

        # 確保特徵陣列是四維的 [B, C, H, W]
        if feature_np.ndim != 4:
            # 若不是四維則拋出錯誤
            raise ValueError(
                "Feature 必須為 [B,C,H,W]，"
                f"目前為：{feature_np.shape}"
            )

        # 取出特徵陣列的通道數 (第 1 維度)
        channel_count = feature_np.shape[1]

        # 暫時阻擋微調框發出訊號，避免設定範圍時重複觸發更新
        self.channel_spin.blockSignals(
            True
        )

        # 重新設定微調框的範圍，從 0 到 (通道數 - 1)
        self.channel_spin.setRange(
            0,
            channel_count - 1,
        )

        # 取得目前的通道索引，若超出範圍則取最大可用通道
        channel_index = min(
            self.channel_spin.value(),
            channel_count - 1,
        )

        # 將微調框的數值設為計算後的通道索引
        self.channel_spin.setValue(
            channel_index
        )

        # 解除微調框的訊號阻擋，恢復正常觸發機制
        self.channel_spin.blockSignals(
            False
        )

        # 取出 Batch 0 中指定通道索引的二維特徵圖 [H, W]
        feature_map = feature_np[
            0,
            channel_index,
        ]

        # 呼叫顯示特徵圖的方法，進行正規化並畫在畫面上
        self.show_feature_map(
            feature_map
        )

        # 更新資訊標籤，顯示形狀、當前通道、最小值、最大值與平均值
        self.info_label.setText(
            f"Shape：{tuple(feature_np.shape)} | "
            f"Channel：{channel_index} | "
            f"Min：{feature_map.min():.6f} | "
            f"Max：{feature_map.max():.6f} | "
            f"Mean：{feature_map.mean():.6f}"
        )

    # 定義將二維特徵圖轉為影像並顯示的方法
    def show_feature_map(self, feature_map):
        # 確保特徵圖為 float32 的 NumPy 陣列
        feature_map = np.asarray(
            feature_map,
            dtype=np.float32,
        )

        # 取得特徵圖中的最小值
        minimum = float(
            feature_map.min()
        )

        # 取得特徵圖中的最大值
        maximum = float(
            feature_map.max()
        )

        # 若最大值與最小值差異過小(接近 0)，避免除以 0
        if maximum - minimum < 1e-8:
            # 產生一個全黑的 8-bit 整數陣列
            normalized = np.zeros_like(
                feature_map,
                dtype=np.uint8,
            )
        else:
            # 將特徵圖數值線性縮放到 0~255，並限制在範圍內，轉為 uint8 型態
            normalized = (
                (
                    feature_map - minimum
                )
                / (
                    maximum - minimum
                )
                * 255.0
            ).clip(
                0,
                255,
            ).astype(
                np.uint8
            )

        # 取得正規化後特徵圖的高與寬
        height, width = normalized.shape

        # 將 NumPy 陣列轉為 PyQt 的 QImage 物件 (灰階 8-bit 格式)，並複製一份以防記憶體釋放
        q_image = QImage(
            normalized.data,
            width,
            height,
            width,
            QImage.Format_Grayscale8,
        ).copy()

        # 將 QImage 轉換為適合顯示的 QPixmap 物件
        pixmap = QPixmap.fromImage(
            q_image
        )

        # 根據標籤元件的大小對 QPixmap 進行等比例縮放，並開啟平滑轉換
        scaled_pixmap = pixmap.scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )

        # 將縮放後的影像設定到標籤元件上顯示
        self.image_label.setPixmap(
            scaled_pixmap
        )

    # 定義透過程式碼選擇特徵來源的方法
    def select_feature(self,feature_key):
        # 在下拉選單中尋找對應 feature_key 的索引值
        index = self.source_combo.findData(feature_key)

        # 若找得到對應的索引值 (>=0)
        if index >= 0:
            # 將下拉選單切換至該選項
            self.source_combo.setCurrentIndex(index)

    # 定義清空所有特徵與畫面的方法
    def clear(self):
        # 清空儲存特徵的字典
        self.current_features = {}

        # 清除特徵圖標籤上的影像
        self.image_label.clear()
        # 重設特徵圖標籤的提示文字
        self.image_label.setText(
            "請先執行特徵擷取"
        )

        # 重設特徵資訊標籤的文字
        self.info_label.setText(
            "尚未載入 Feature Maps"
        )

        # 將通道微調框的範圍重設為 0
        self.channel_spin.setRange(
            0,
            0,
        )