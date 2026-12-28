# 匯入 OpenCV 函式庫用於影像色彩空間轉換處理。
import cv2
# 從 PyQt5.QtCore 模組匯入 Qt 列舉常數用於設定置中對齊與平滑縮放模式。
from PyQt5.QtCore import Qt
# 從 PyQt5.QtGui 模組匯入 QImage 與 QPixmap 類別用於建構與縮放介面影像。
from PyQt5.QtGui import QImage, QPixmap
# 從 PyQt5.QtWidgets 模組匯入基礎視窗元件、文字標籤與垂直版面配置器類別。
from PyQt5.QtWidgets import QWidget, QLabel, QVBoxLayout


# 定義在檢測介面中顯示即時或靜態影像並維持原始長寬比例的顯示區類別。
class ImageView(QWidget):
    # 類別文件字串說明影像顯示區的畫面渲染職責與不涉及的底層演算法。
    """
    影像顯示區。

    職責：
1. 顯示 OpenCV frame
2. 不做 YOLO
3. 不做 Sobel
4. 不做模型推論
    """

    # 定義初始化方法並建立影像顯示標籤與配置垂直版面。
    def __init__(self):
        # 呼叫父類別建構子完成 QWidget 初始化。
        super().__init__()

        # 實例化用於承載影像畫面與初始提示文字的標籤元件。
        self.create_widgets()
        # 建構並套用使影像標籤填滿整個顯示區的垂直版面配置。
        self.build_layout()

    # 定義建立置中對齊的影像顯示標籤並設定最小尺寸與深色外觀樣式的方法。
    def create_widgets(self):
        # 建立顯示影格畫面與初始待機提示文字的標籤元件。
        self.image_label = QLabel("尚未啟動檢測")
        # 設定標籤內的文字與圖片皆採用水平與垂直置中對齊。
        self.image_label.setAlignment(Qt.AlignCenter)
        # 限制影像顯示區域的最小寬度為 900 像素且最小高度為 650 像素。
        self.image_label.setMinimumSize(900, 650)

        # 設定深灰底色、白色字體與外框線條的樣式表以突顯檢測影像。
        self.image_label.setStyleSheet("""
            QLabel {
                background-color: #111;
                color: white;
                font-size: 20px;
                border: 2px solid #333;
            }
        """)

    # 定義建立垂直版面配置器並將影像標籤加入顯示區的方法。
    def build_layout(self):
        # 建立垂直方向排列的版面配置器實例。
        layout = QVBoxLayout()
        # 將影像顯示標籤加入垂直版面配置中。
        layout.addWidget(self.image_label)
        # 將組裝完成的垂直版面配置套用至當前影像顯示區。
        self.setLayout(layout)

    # 定義將 OpenCV 陣列影格轉換為 Qt 像素圖並等比例縮放顯示的方法。
    def show_frame(self, frame):
        # 方法文件字串說明輸入參數必須為 OpenCV BGR 格式的 NumPy 陣列。
        """
        顯示 OpenCV BGR frame。

        Parameters
        ----------
        frame : numpy.ndarray
            OpenCV 影像，格式為 BGR。
        """
        # 若傳入的影像影格為空值則在標籤上顯示影像為空提示並返回。
        if frame is None:
            # 更新標籤文字提示目前無有效影像可顯示。
            self.image_label.setText("影像為空")
            return

        # 將 OpenCV 預設的 BGR 色彩通道順序轉換為標準 RGB 格式。
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 從 RGB 影像陣列形狀中解包取得高度、寬度與色彩通道數。
        height, width, channel = rgb_frame.shape
        # 計算影像每一列像素所佔用的記憶體位元組跨距。
        bytes_per_line = channel * width

        # 使用 RGB 陣列記憶體緩衝區與尺寸參數建構 24 位元 RGB 格式的 QImage 物件。
        q_image = QImage(
            # 傳入 RGB 影像陣列的底層連續記憶體指標。
            rgb_frame.data,
            # 傳入影像的像素寬度。
            width,
            # 傳入影像的像素高度。
            height,
            # 傳入每列掃描線的位元組數量。
            bytes_per_line,
            # 指定影像像素格式為每像素三通道 8 位元 RGB888。
            QImage.Format_RGB888
        )

        # 將 QImage 物件轉換為適合介面繪製顯示的 QPixmap 像素圖物件。
        pixmap = QPixmap.fromImage(q_image)

        # 依照目前標籤元件的寬高尺寸進行維持原始長寬比的平滑縮放。
        scaled_pixmap = pixmap.scaled(
            # 取得目前影像標籤元件的可用寬度。
            self.image_label.width(),
            # 取得目前影像標籤元件的可用高度。
            self.image_label.height(),
            # 指定縮放時保持原始影像長寬比例不變形。
            Qt.KeepAspectRatio,
            # 指定採用雙線性平滑內插演算法提升縮放畫質。
            Qt.SmoothTransformation
        )

        # 將等比例縮放完成的像素圖設定至影像標籤上進行顯示。
        self.image_label.setPixmap(scaled_pixmap)

    # 定義清除目前顯示的影格畫面並恢復為初始待機提示文字的方法。
    def clear(self):
        # 清除影像標籤上現有的像素圖內容。
        self.image_label.clear()
        # 將影像標籤文字重設為尚未啟動檢測的預設提示。
        self.image_label.setText("尚未啟動檢測")