import sys
from PyQt5.QtWidgets import QApplication

from View.inspection_view import InspectionView
from Controller.inspection_controller import InspectionController


# 直接執行此檔案時啟動檢測介面。
if __name__ == "__main__":
    # 將命令列參數交給 Qt 應用程式。
    app = QApplication(sys.argv)

    # 建立檢測主視窗。
    window = InspectionView()

    # 保留主控制器以處理各頁面的操作。
    controller = InspectionController(window)

    # 以最大化模式顯示主視窗。
    window.showMaximized()

    # 將 Qt 事件迴圈的結束狀態回傳給作業系統。
    sys.exit(app.exec_())