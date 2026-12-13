import sys
from pyqtgraph.Qt import QtWidgets
from api.src._data_loader import FileDataLoader
from api.src._plotter import Plotter


def showPlottingOf(path: str) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    plotter = Plotter(data_loader=FileDataLoader(path))
    plotter.refresh()
    sys.exit(app.exec())


if __name__ == "__main__":
    showPlottingOf(input("Please give me the absolute path to the recorded data file (.h5): "))