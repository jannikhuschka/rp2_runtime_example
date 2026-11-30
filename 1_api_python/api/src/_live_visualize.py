import time

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore
from pylsl import StreamInlet, resolve_bypred, proc_threadsafe
from api.src._helper import DaqChannelDescription, parse_channels_from_lsl_info


class RingBuffer:
    def __init__(self, size: int) -> None:
        self._size = size
        self._data = np.zeros(2 * size)
        self._ptr = 0
        self._filled = 0

    def extend(self, values: np.ndarray) -> None:
        values = np.asarray(values)[-self._size:]
        n = len(values)
        idx = (self._ptr + np.arange(n)) % self._size
        self._data[idx] = values
        self._data[idx + self._size] = values
        self._ptr = (self._ptr + n) % self._size
        self._filled = min(self._filled + n, self._size)

    def get(self) -> np.ndarray:
        if self._filled < self._size:
            return self._data[:self._filled]
        return self._data[self._ptr:self._ptr + self._size]

    def __len__(self) -> int:
        return self._filled


class LivePlotter:
    UPDATE_INTERVAL_MS: int = 33
    LINE_WIDTH: int = 2

    def __init__(self, window_width_sec: float | int, streams_to_plot: list[str] | None = None):
        self._window_width_sec = float(window_width_sec)
        self.inlet_by_name: dict[str, StreamInlet] = self._connect_lsl_streams(streams_to_plot=streams_to_plot)

        self.channels: list[tuple[str, int, DaqChannelDescription]] = []
        self.data_buffers: list[RingBuffer] = []
        self.time_buffers: list[RingBuffer] = []

        for stream_name, inlet in self.inlet_by_name.items():
            srate = inlet.info().nominal_srate()
            max_samples = max(1, int(round((srate if srate > 0 else 1000.0) * self._window_width_sec)))

            for ch_idx, ch_desc in enumerate(parse_channels_from_lsl_info(inlet.info())):
                if ch_desc.plot_pos is not None:
                    self.channels.append((stream_name, ch_idx, ch_desc))
                    self.data_buffers.append(RingBuffer(max_samples))
                    self.time_buffers.append(RingBuffer(max_samples))

        self._start_time = time.monotonic()
        self._last_runtime_sec = -1

        self._init_ui()
        self.timer = self._init_timer()

    def _connect_lsl_streams(self, streams_to_plot: list[str] | None = None, timeout: float = 2.0) -> dict[str, StreamInlet]:
        inlets: dict[str, StreamInlet] = {}

        if not streams_to_plot:
            raise RuntimeError("No streams to plot were specified!")

        for name in dict.fromkeys(streams_to_plot):
            streams = resolve_bypred(predicate=f"name='{name}'", minimum=1, timeout=timeout)
            if not streams:
                raise RuntimeError(f"LSL Stream '{name}' was not found in {timeout}s!")
            inlets[name] = StreamInlet(
                streams[0],
                max_buflen=60,
                max_chunklen=4096,
                recover=True,
                processing_flags=proc_threadsafe,
            )
        return inlets

    def _init_ui(self) -> None:
        self._win = pg.GraphicsLayoutWidget(show=True, title="LSL Live Plot\t Runtime: 00:00:00")
        self._win.resize(1400, 700)

        self.plots = {}
        self.curves = {}

        channels_by_pos: dict[tuple[int, int], list[DaqChannelDescription]] = {}
        for _, _, ch_description in self.channels:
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
                plot_item.setXRange(-self._window_width_sec, 0.0, padding=0.0)

                combined_label = " / ".join(c.label for c in group if c.label)
                unique_units = list(dict.fromkeys(c.unit for c in group if c.unit))
                combined_unit = " / ".join(unique_units)
                plot_item.setLabel("left", combined_label, units=combined_unit)
                plot_item.setLabel("bottom", "Time", units="s")

                self.plots[(row, col)] = plot_item

        for stream_name, ch_idx, ch_description in self.channels:
            pos = ch_description.plot_pos
            pen = pg.mkPen(color=ch_description.curve_color, width=self.LINE_WIDTH)
            self.curves[(stream_name, ch_idx, pos)] = self.plots[pos].plot(pen=pen, name=ch_description.label)

    def _init_timer(self) -> QtCore.QTimer:
        timer = QtCore.QTimer()
        timer.timeout.connect(self._update)
        timer.start(self.UPDATE_INTERVAL_MS)
        return timer

    def _update(self) -> None:
        self._update_runtime()
        self._update_plots()

    def _update_runtime(self) -> None:
        elapsed = int(time.monotonic() - self._start_time)
        if elapsed == self._last_runtime_sec:
            return
        self._last_runtime_sec = elapsed
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        self._win.setWindowTitle(f"LSL Live Plot\t Runtime: {hours:02d}:{minutes:02d}:{seconds:02d}")

    def _update_plots(self) -> None:
        chunks_by_stream: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for stream_name, inlet in self.inlet_by_name.items():
            chunk, timestamps = inlet.pull_chunk(timeout=0.0, max_samples=4096)
            if chunk and timestamps:
                chunks_by_stream[stream_name] = (
                    np.asarray(chunk, dtype=np.float32),
                    np.asarray(timestamps, dtype=np.float64),
                )

        for idx, (stream_name, ch_idx, ch_description) in enumerate(self.channels):
            if stream_name in chunks_by_stream:
                data, ts = chunks_by_stream[stream_name]
                if data.ndim > 1 and data.shape[1] > ch_idx:
                    values = data[:, ch_idx]
                else:
                    values = data[:, 0] if data.ndim > 1 else data
                self.data_buffers[idx].extend(values)
                self.time_buffers[idx].extend(ts)

            y_data = self.data_buffers[idx].get()
            t_data = self.time_buffers[idx].get()
            if len(y_data) > 0 and len(t_data) == len(y_data):
                x_rel = t_data - t_data[-1]
                self.curves[(stream_name, ch_idx, ch_description.plot_pos)].setData(
                    x_rel, y_data, skipFiniteCheck=True
                )