import time

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore

from api.src._data_loader import BaseDataLoader, ChannelKey, LSLDataLoader
from api.src._helper import DaqChannelDescription


class Plotter:
    """Pure PyQtGraph visualization component decoupled from the underlying data source."""

    LINE_WIDTH: int = 2

    def __init__(self, data_loader: BaseDataLoader) -> None:
        self._loader = data_loader
        self._start_time = time.monotonic()
        self._last_runtime_sec = -1

        self.plots: dict[tuple[int, int], pg.PlotItem] = {}
        self.curves: dict[ChannelKey, pg.PlotDataItem] = {}

        self._init_ui()

    def _init_ui(self) -> None:
        self._win = pg.GraphicsLayoutWidget(show=True, title="LSL Live Plot\t Runtime: 00:00:00")
        self._win.resize(1400, 700)

        channels = self._loader.get_channels()
        channels_by_pos: dict[tuple[int, int], list[DaqChannelDescription]] = {}
        for _, _, ch_description in channels:
            if ch_description.plot_pos is not None:
                channels_by_pos.setdefault(ch_description.plot_pos, []).append(ch_description)

        if not channels_by_pos:
            return

        num_rows = max(pos[0] for pos in channels_by_pos) + 1
        num_cols = max(pos[1] for pos in channels_by_pos) + 1

        for row in range(num_rows):
            for col in range(num_cols):
                group = channels_by_pos.get((row, col))
                if not group:
                    self._win.addViewBox(row=row, col=col)
                    continue

                title = next((c.plot_title for c in group if c.plot_title), None)
                if title is None:
                    title = " / ".join(c.label for c in group if c.label)

                plot_item = self._win.addPlot(row=row, col=col, title=title)
                plot_item.showGrid(x=True, y=True, alpha=0.3)
                plot_item.addLegend()
                plot_item.setDownsampling(auto=True, mode="peak")
                plot_item.setClipToView(True)

                if self._loader.is_data_live_collected and self._loader.window_width_sec is not None:
                    plot_item.setXRange(-self._loader.window_width_sec, 0.0, padding=0.0)
                else:
                    plot_item.enableAutoRange(axis="x", enable=True)

                combined_label = " / ".join(c.label for c in group if c.label)
                unique_units = list(dict.fromkeys(c.unit for c in group if c.unit))
                combined_unit = " / ".join(unique_units)
                plot_item.setLabel("left", combined_label, units=combined_unit)
                plot_item.setLabel("bottom", "Time", units="s")

                self.plots[(row, col)] = plot_item

        for stream_name, ch_idx, ch_description in channels:
            pos = ch_description.plot_pos
            pen = pg.mkPen(color=ch_description.curve_color, width=self.LINE_WIDTH)
            self.curves[(stream_name, ch_idx, pos)] = self.plots[pos].plot(pen=pen, name=ch_description.label)

    def _update_runtime(self) -> None:
        if not self._loader.is_data_live_collected:
            return
        elapsed = int(time.monotonic() - self._start_time)
        if elapsed == self._last_runtime_sec:
            return
        self._last_runtime_sec = elapsed
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        self._win.setWindowTitle(f"LSL Live Plot\t Runtime: {hours:02d}:{minutes:02d}:{seconds:02d}")

    def refresh(self) -> None:
        """Pull latest (x, y) vectors from the DataLoader and update all plot curves."""
        self._update_runtime()
        plot_data = self._loader.get_plot_data()
        for key, (x_data, y_data) in plot_data.items():
            curve = self.curves.get(key)
            if curve is not None and len(y_data) > 0 and len(x_data) == len(y_data):
                curve.setData(x_data, y_data, skipFiniteCheck=True)


class LivePlotter:
    """Wrapper combining LSLDataLoader, Plotter, and a QTimer for live plotting."""

    UPDATE_INTERVAL_MS: int = 50

    def __init__(self, window_width_sec: float | int, streams_to_plot: list[str] | None = None) -> None:
        self.loader = LSLDataLoader(streams_to_plot=streams_to_plot, window_width_sec=window_width_sec)
        self.plotter = Plotter(data_loader=self.loader)

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.plotter.refresh)
        self.timer.start(self.UPDATE_INTERVAL_MS)