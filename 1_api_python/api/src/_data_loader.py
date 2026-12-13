from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from pylsl import StreamInlet, proc_threadsafe, resolve_bypred

from api.data_api import DataAPI
from api.src._helper import DaqChannelDescription, parse_channels_from_lsl_info

ChannelKey = tuple[str, int, tuple[int, int]]
ChannelEntry = tuple[str, int, DaqChannelDescription]


class RingBuffer:
    def __init__(self, size: int) -> None:
        self._size = size
        self._data = np.zeros(2 * size, dtype=np.float64)
        self._ptr = 0
        self._filled = 0

    def extend(self, values: np.ndarray) -> None:
        values = np.asarray(values)[-self._size :]
        n = len(values)
        if n == 0:
            return
        idx = (self._ptr + np.arange(n)) % self._size
        self._data[idx] = values
        self._data[idx + self._size] = values
        self._ptr = (self._ptr + n) % self._size
        self._filled = min(self._filled + n, self._size)

    def get(self) -> np.ndarray:
        if self._filled < self._size:
            return self._data[: self._filled]
        return self._data[self._ptr : self._ptr + self._size]

    def __len__(self) -> int:
        return self._filled


class BaseDataLoader(ABC):
    """Abstract interface providing channel metadata and (x, y) plot data for the Plotter."""

    @property
    @abstractmethod
    def is_data_live_collected(self) -> bool:
        """True if data arrives continuously (rolling window), False for static recordings."""

    @property
    def window_width_sec(self) -> float | None:
        """Rolling window width in seconds (only relevant when is_live is True)."""
        return None

    @abstractmethod
    def get_channels(self) -> list[ChannelEntry]:
        """Return all plottable channels as (stream_name, channel_idx, DaqChannelDescription)."""

    @abstractmethod
    def get_plot_data(self) -> dict[ChannelKey, tuple[np.ndarray, np.ndarray]]:
        """Return mapping from (stream_name, channel_idx, plot_pos) to (x_timestamps, y_values)."""


class LSLDataLoader(BaseDataLoader):
    """DataLoader that pulls live chunks from one or more LSL streams into RingBuffers."""

    def __init__(
        self,
        streams_to_plot: list[str] | None,
        window_width_sec: float | int = 10.0,
        timeout: float = 2.0,
    ) -> None:
        self._window_width_sec = float(window_width_sec)
        self._inlet_by_name: dict[str, StreamInlet] = self._connect_lsl_streams(
            streams_to_plot=streams_to_plot,
            timeout=timeout,
        )
        self._channels: list[ChannelEntry] = []
        self._data_buffers: list[RingBuffer] = []
        self._time_buffers: list[RingBuffer] = []

        for stream_name, inlet in self._inlet_by_name.items():
            srate = inlet.info().nominal_srate()
            max_samples = max(1, int(round((srate if srate > 0 else 1000.0) * self._window_width_sec)))

            for ch_idx, ch_desc in enumerate(parse_channels_from_lsl_info(inlet.info())):
                if ch_desc.plot_pos is not None:
                    self._channels.append((stream_name, ch_idx, ch_desc))
                    self._data_buffers.append(RingBuffer(max_samples))
                    self._time_buffers.append(RingBuffer(max_samples))

    @staticmethod
    def _connect_lsl_streams(
        streams_to_plot: list[str] | None,
        timeout: float = 2.0,
    ) -> dict[str, StreamInlet]:
        if not streams_to_plot:
            raise RuntimeError("No streams to plot were specified!")

        inlets: dict[str, StreamInlet] = {}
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

    @property
    def is_data_live_collected(self) -> bool:
        return True

    @property
    def window_width_sec(self) -> float:
        return self._window_width_sec

    def get_channels(self) -> list[ChannelEntry]:
        return self._channels

    def get_plot_data(self) -> dict[ChannelKey, tuple[np.ndarray, np.ndarray]]:
        chunks_by_stream: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for stream_name, inlet in self._inlet_by_name.items():
            chunk, timestamps = inlet.pull_chunk(timeout=0.0, max_samples=4096)
            if chunk and timestamps:
                chunks_by_stream[stream_name] = (
                    np.asarray(chunk, dtype=np.float32),
                    np.asarray(timestamps, dtype=np.float64),
                )

        plot_data: dict[ChannelKey, tuple[np.ndarray, np.ndarray]] = {}
        for idx, (stream_name, ch_idx, ch_desc) in enumerate(self._channels):
            if stream_name in chunks_by_stream:
                data, ts = chunks_by_stream[stream_name]
                if data.ndim > 1 and data.shape[1] > ch_idx:
                    values = data[:, ch_idx]
                else:
                    values = data[:, 0] if data.ndim > 1 else data
                self._data_buffers[idx].extend(values)
                self._time_buffers[idx].extend(ts)

            y_data = self._data_buffers[idx].get()
            t_data = self._time_buffers[idx].get()
            if len(y_data) > 0 and len(t_data) == len(y_data) and ch_desc.plot_pos is not None:
                cutoff = t_data[-1] - self._window_width_sec
                start_idx = int(np.searchsorted(t_data, cutoff))
                x_rel = t_data[start_idx:] - t_data[-1]
                plot_data[(stream_name, ch_idx, ch_desc.plot_pos)] = (x_rel, y_data[start_idx:])

        return plot_data


class FileDataLoader(BaseDataLoader):
    """DataLoader that loads recorded HDF5 datasets via DataAPI for offline plotting."""

    def __init__(
        self,
        path: Path | str,
        stream_names: list[str] | None = None,
        file_index: int = 0,
    ) -> None:
        target = Path(path).resolve()
        if not target.exists():
            raise FileNotFoundError(f"HDF5 path does not exist: {target}")

        if target.is_file():
            api = DataAPI(path2data=target.parent)
            files = api.get_overview_files
            try:
                resolved_idx = files.index(target)
            except ValueError as exc:
                raise ValueError(f"File '{target.name}' is not a valid .h5 recording") from exc
            api.select_file(resolved_idx)
        else:
            api = DataAPI(path2data=target)
            api.select_file(file_index)

        available_streams = api.get_overview_datatypes()
        selected_streams = stream_names if stream_names is not None else available_streams

        self._channels: list[ChannelEntry] = []
        self._plot_data: dict[ChannelKey, tuple[np.ndarray, np.ndarray]] = {}

        for stream_name in selected_streams:
            recording = api.get_data(stream_name)
            t_rel = recording.time - recording.time[0] if len(recording.time) > 0 else recording.time

            for ch_idx, ch_desc in enumerate(recording.channels):
                if ch_desc.plot_pos is not None:
                    self._channels.append((stream_name, ch_idx, ch_desc))
                    y_values = recording.data[ch_idx, :]
                    self._plot_data[(stream_name, ch_idx, ch_desc.plot_pos)] = (t_rel, y_values)

    @property
    def is_data_live_collected(self) -> bool:
        return False

    def get_channels(self) -> list[ChannelEntry]:
        return self._channels

    def get_plot_data(self) -> dict[ChannelKey, tuple[np.ndarray, np.ndarray]]:
        return self._plot_data