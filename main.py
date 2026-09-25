import sys
from PyQt5.QtWidgets import QApplication

from View.inspection_view import InspectionView
from Controller.inspection_controller import InspectionController


if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = InspectionView()

    controller = InspectionController(window)

    window.showMaximized()

    sys.exit(app.exec_())