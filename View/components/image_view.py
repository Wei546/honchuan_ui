# View/components/image_view.py

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QWidget, QLabel, QVBoxLayout


class ImageView(QWidget):
    """
    影像顯示區。

    職責：
    1. 顯示 OpenCV frame
    2. 不做 YOLO
    3. 不做 Sobel
    4. 不做模型推論
    """

    def __init__(self):
        super().__init__()

        self.create_widgets()
        self.build_layout()

    def create_widgets(self):
        self.image_label = QLabel("尚未啟動檢測")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(900, 650)

        self.image_label.setStyleSheet("""
            QLabel {
                background-color: #111;
                color: white;
                font-size: 20px;
                border: 2px solid #333;
            }
        """)

    def build_layout(self):
        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        self.setLayout(layout)

    def show_frame(self, frame):
        """
        顯示 OpenCV BGR frame。

        Parameters
        ----------
        frame : numpy.ndarray
            OpenCV 影像，格式為 BGR。
        """
        if frame is None:
            self.image_label.setText("影像為空")
            return

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        height, width, channel = rgb_frame.shape
        bytes_per_line = channel * width

        q_image = QImage(
            rgb_frame.data,
            width,
            height,
            bytes_per_line,
            QImage.Format_RGB888
        )

        pixmap = QPixmap.fromImage(q_image)

        scaled_pixmap = pixmap.scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.image_label.setPixmap(scaled_pixmap)

    def clear(self):
        self.image_label.clear()
        self.image_label.setText("尚未啟動檢測")