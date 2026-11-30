import h5py
import numpy as np
from dataclasses import dataclass
from logging import getLogger, Logger
from pathlib import Path
from api.src._helper import DaqChannelDescription


@dataclass(frozen=True)
class StreamRecording:
    """Data class with recorded transient data
    Attributes:
        sampling_rate:  Float with defined sampling rate [Hz]
        num_channels:   Integer with number of channels
        time:           Numpy array with timestamps [sec]
        data:           Numpy array with raw data
        file:           String with path to file
        type:           Type of data, e.g. "sensor" or "utilization"
        channels:       List of DaqChannelDescription objects with all channel & plot metadata
    """
    sampling_rate: float
    time: np.ndarray
    data: np.ndarray
    type: str
    file: str
    channels: list[DaqChannelDescription]

    @property
    def num_channels(self) -> int:
        return len(self.channels)

    @property
    def units(self) -> list[str]:
        return [ch.unit for ch in self.channels]

    @property
    def label(self) -> list[str|None]:
        return [ch.label for ch in self.channels]

    @property
    def layout(self) -> list[list[int]]:
        return [ch.layout if ch.layout is not None else [idx] for idx, ch in enumerate(self.channels)]

    @property
    def get_sampling_rate(self) -> float:
        return float(1/np.mean(np.diff(self.time)))

    @property
    def get_period_std(self) -> float:
        return float(np.std(np.diff(self.time)))


class DataAPI:
    __overview: list[Path]
    __logger: Logger
    __file: Path

    def __init__(self, path2data: Path | str) -> None:
        """Class for loading and processing the measured DAQ data
        :param path2data:   Path or string with path to the folder in which data is saved
        :return:            None
        """
        path = Path(path2data) if type(path2data) == str else path2data
        self.__logger = getLogger(__name__)
        self.__overview = [file.absolute() for file in path.glob("*.h5")]

    @property
    def get_overview_files(self) -> list[Path]:
        """Returning a list with data files in the folder"""
        return [file for file in self.__overview]

    @property
    def is_utilization_available(self) -> bool:
        """Returning True if utilization data is available, False otherwise"""
        try:
            self.get_utilization()
        except ValueError:
            return False
        else:
            return True

    def get_overview_datatypes(self) -> list[str]:
        """Get a list with available datatypes to load from file"""
        if not self.__file:
            raise ValueError("Please select a file first!")
        with h5py.File(self.__file, "r") as f:
            overview = [type.split("_")[0] for type in f.keys() if "_data" in type]
            f.close()
        return overview

    def select_file(self, file_number: int) -> None:
        """Selecting file by number for processing
        :param file_number: Integer with number of the file
        :return:            None
        """
        if not self.get_overview_files:
            raise ValueError(f"No files available at : {self.__overview}")
        if file_number >= len(self.get_overview_files) or file_number < 0:
            raise ValueError(f"Index {file_number} out of range (available: {len(self.get_overview_files)})")
        self.__file = self.get_overview_files[file_number]
        self.__logger.info(f"Read file: {self.__file}")

    def get_file_name(self) -> str:
        """Returning the data file name of the corresponding use case"""
        return str(self.__file.name)

    def get_path2file(self) -> str:
        """Returning the path to the data file"""
        return str(self.__file)

    @staticmethod
    def _decode_str_list(raw_attr) -> list[str]:
        return [val.decode("utf-8") if isinstance(val, bytes) else str(val) for val in raw_attr]

    @staticmethod
    def _parse_layout_attr(raw_layout, num_channels: int) -> list[list[int]]:
        layout_str = raw_layout.decode("utf-8") if isinstance(raw_layout, bytes) else str(raw_layout)
        inner = layout_str.strip()
        if inner.startswith("[[") and inner.endswith("]]"):
            parts = inner[2:-2].split("], [")
            return [[int(x) for x in p.split(",") if x.strip()] for p in parts]
        return [[idx] for idx in range(num_channels)]

    def __read_data_file(self, name: str) -> StreamRecording:
        with h5py.File(self.__file, "r") as f:
            self.__logger.info(f"Datasets in file: {list(f.keys())}")
            self.__logger.info(f"Meta info: {list(f.attrs.keys())}")

            ds = f[f"{name}_data"]
            num_channels = int(ds.attrs["channel_count"])

            units = self._decode_str_list(ds.attrs["unit"])
            labels = self._decode_str_list(ds.attrs["label"])
            layouts = self._parse_layout_attr(ds.attrs["layout"], num_channels)
            raw_titles = self._decode_str_list(ds.attrs.get("plot_title")if ds.attrs.get("plot_title") is not None else [])
            raw_colors = self._decode_str_list(ds.attrs.get("curve_color")if ds.attrs.get("curve_color") is not None else [])
            raw_pos = ds.attrs.get("plot_pos")

            channels: list[DaqChannelDescription] = []
            for idx in range(num_channels):
                plot_pos = None
                if raw_pos is not None and idx < len(raw_pos):
                    r, c = int(raw_pos[idx][0]), int(raw_pos[idx][1])
                    if r >= 0 and c >= 0:
                        plot_pos = (r, c)

                channels.append(
                    DaqChannelDescription(
                        label=labels[idx] if idx < len(labels) else f"CH{idx}",
                        unit=units[idx] if idx < len(units) else "LSB",
                        layout=layouts[idx] if idx < len(layouts) else [idx],
                        plot_title=raw_titles[idx] or None,
                        plot_pos=plot_pos,
                        curve_color=raw_colors[idx] or None,
                    )
                )

            data = StreamRecording(
                sampling_rate=f[f"{name}_data"].attrs["sampling_rate"],
                time=np.array(f[f"{name}_time"][:]),
                data=np.transpose(f[f"{name}_data"][:]),
                type=f[f"{name}_data"].attrs["type"],
                file=str(self.__file),
                channels=channels
            )
            f.close()
        return data

    def get_data(self, name: str) -> StreamRecording:
        """Reading data content from file
        :param name:    Name of the dataset subset, available in the file
        :return:        Class StreamRecording with information, timestamps and raw data
        """
        if not self.__file:
            raise ValueError("Please select a file first!")
        if not name in self.get_overview_datatypes():
            raise ValueError(f"Dataset with {name} is not available ({self.get_overview_datatypes()}")
        return self.__read_data_file(name)

    def get_utilization(self) -> StreamRecording:
        """Reading utilization content from file
        :return:        Class StreamRecording with information, timestamps and raw data
        """
        return self.get_data('util')
