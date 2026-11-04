"""
Vibration Data Loader

Handles loading and parsing of vibration signal CSV files with metadata extraction.
Respects temporal structure and provides data integrity validation.

Design Decisions:
- Each CSV file is treated as an independent measurement session
- Metadata (timestamp, sensor info) is extracted and preserved
- No random sampling across files to prevent temporal leakage
"""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class SensorMetadata:
    """Metadata extracted from vibration signal file header."""
    
    com_port: Optional[int] = None
    node_id: Optional[int] = None
    serial_number: Optional[str] = None
    firmware_version: Optional[str] = None
    timestamp: Optional[datetime] = None
    active_channels: Optional[int] = None
    channel: Optional[int] = None
    units: str = "m/s²"
    slope: Optional[float] = None
    offset: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "com_port": self.com_port,
            "node_id": self.node_id,
            "serial_number": self.serial_number,
            "firmware_version": self.firmware_version,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "active_channels": self.active_channels,
            "channel": self.channel,
            "units": self.units,
            "slope": self.slope,
            "offset": self.offset,
        }


@dataclass
class VibrationSample:
    """
    Single vibration measurement sample.
    
    Attributes:
        signal: 1D numpy array of acceleration values
        metadata: Sensor and acquisition metadata
        condition: Fault condition label (Ideal, Cracking, Offset_Pulley, Wear)
        axis: Measurement axis (X, Y, Z)
        file_id: Unique identifier for source file
        file_path: Original file path for traceability
    """
    
    signal: np.ndarray
    metadata: SensorMetadata
    condition: str
    axis: str
    file_id: str
    file_path: Path
    
    @property
    def n_samples(self) -> int:
        """Number of samples in signal."""
        return len(self.signal)
    
    @property
    def rms(self) -> float:
        """Root mean square of signal (quick diagnostic)."""
        return np.sqrt(np.mean(self.signal ** 2))
    
    def __repr__(self) -> str:
        return (
            f"VibrationSample(condition='{self.condition}', axis='{self.axis}', "
            f"n_samples={self.n_samples}, rms={self.rms:.4f})"
        )


class VibrationDataLoader:
    """
    Loader for vibration fault diagnosis dataset.
    
    Handles:
    - CSV parsing with metadata extraction
    - Multi-axis data organization
    - Data integrity validation
    - Catalog generation for experiment tracking
    
    Example:
        loader = VibrationDataLoader("Data/")
        samples = loader.load_all()
        catalog = loader.get_catalog()
    """
    
    FAULT_CONDITIONS = ["Ideal", "Cracking", "Offset_Pulley", "Wear"]
    AXES = ["X", "Y", "Z"]
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        exclude_file_ids: Optional[Iterable[str]] = None,
    ):
        """
        Initialize loader with data directory path.
        
        Args:
            data_dir: Path to root data directory containing condition folders
            exclude_file_ids: file_ids (e.g. "Wear_Y_M(11)") to skip in
                load_condition/load_all. See configs/data_quality.yaml and
                load_exclusions().
        """
        self.data_dir = Path(data_dir)
        self.exclude_file_ids = set(exclude_file_ids or [])
        self._validate_directory_structure()
        self._catalog: Optional[pd.DataFrame] = None
    
    def _validate_directory_structure(self) -> None:
        """Verify expected directory structure exists."""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        missing = []
        for condition in self.FAULT_CONDITIONS:
            condition_dir = self.data_dir / condition
            if not condition_dir.exists():
                missing.append(condition)
        
        if missing:
            raise ValueError(
                f"Missing condition directories: {missing}. "
                f"Expected structure: Data/{{Ideal,Cracking,Offset_Pulley,Wear}}/..."
            )
    
    def _parse_metadata(self, lines: List[str]) -> Tuple[SensorMetadata, int]:
        """
        Parse header metadata from CSV file.
        
        Args:
            lines: Raw lines from CSV file
            
        Returns:
            Tuple of (SensorMetadata, data_start_line_index)
        """
        metadata = SensorMetadata()
        # No data rows found -> point past the end (never re-parse header lines as data)
        data_start = len(lines)
        
        channel_specs: Dict[int, Dict] = {}
        sweep_channel: Optional[int] = None

        for i, line in enumerate(lines):
            # Strip whitespace and trailing empty cells: some files were
            # re-saved by a spreadsheet and carry ",,,,,,," padding.
            line = line.strip().rstrip(",").strip()
            
            # Parse known metadata fields
            if line.startswith("Com,"):
                try:
                    metadata.com_port = int(line.split(",")[1].strip())
                except (ValueError, IndexError):
                    pass
                    
            elif line.startswith("Node,"):
                try:
                    metadata.node_id = int(line.split(",")[1].strip())
                except (ValueError, IndexError):
                    pass
                    
            elif line.startswith("SN,"):
                try:
                    metadata.serial_number = line.split(",")[1].strip()
                except IndexError:
                    pass
                    
            elif line.startswith("Firmware,"):
                try:
                    metadata.firmware_version = line.split(",")[1].strip()
                except IndexError:
                    pass
                    
            elif line.startswith("Time,"):
                try:
                    time_str = line.split(",", 1)[1].strip()
                    metadata.timestamp = datetime.strptime(
                        time_str, "%m/%d/%Y %H:%M:%S"
                    )
                except (ValueError, IndexError):
                    pass
                    
            elif line.startswith("Actual Active Channels,"):
                try:
                    metadata.active_channels = int(line.split(",")[1].strip())
                except (ValueError, IndexError):
                    pass
                    
            elif ",Channel," in line:
                # Parse: ,Channel,3,Units,m/s²,Slope,0.128192,Offset,-259.011
                # A header may list several channels; keep each spec and pick
                # the one actually recorded (see "Sweeps" line) afterwards.
                parts = [p.strip() for p in line.split(",")]
                spec: Dict = {}
                for j, part in enumerate(parts[:-1]):
                    nxt = parts[j + 1]
                    try:
                        if part == "Channel":
                            spec["channel"] = int(nxt)
                        elif part == "Units":
                            spec["units"] = nxt
                        elif part == "Slope":
                            spec["slope"] = float(nxt)
                        elif part == "Offset":
                            spec["offset"] = float(nxt)
                    except ValueError:
                        pass
                if "channel" in spec:
                    channel_specs[spec["channel"]] = spec

            elif line.startswith("Sweeps,"):
                # Parse: Sweeps,Channel 3  -> channel whose data follows
                m = re.search(r"Channel\s*(\d+)", line)
                if m:
                    sweep_channel = int(m.group(1))
            
            # Detect start of data (numeric index in first column)
            if line and line[0].isdigit():
                # Verify it's actually data (index,value format)
                parts = line.split(",")
                if len(parts) >= 2:
                    try:
                        int(parts[0])
                        float(parts[1])
                        data_start = i
                        break
                    except ValueError:
                        pass

        # Resolve which channel's calibration applies to the data
        if channel_specs:
            if sweep_channel in channel_specs:
                chosen = channel_specs[sweep_channel]
            else:
                chosen = channel_specs[next(iter(channel_specs))]
            metadata.channel = chosen.get("channel")
            metadata.units = chosen.get("units", metadata.units)
            metadata.slope = chosen.get("slope")
            metadata.offset = chosen.get("offset")
        if sweep_channel is not None:
            metadata.channel = sweep_channel
        
        return metadata, data_start
    
    def _parse_signal_data(self, lines: List[str], start_idx: int) -> np.ndarray:
        """
        Parse signal values from CSV data section.
        
        Args:
            lines: Raw lines from CSV file
            start_idx: Line index where data begins
            
        Returns:
            1D numpy array of acceleration values
        """
        values = []
        
        for line in lines[start_idx:]:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split(",")
            if len(parts) >= 2:
                try:
                    # Format: index,value
                    value = float(parts[1])
                    values.append(value)
                except ValueError:
                    # Skip malformed lines
                    continue
        
        return np.array(values, dtype=np.float64)
    
    def load_file(self, file_path: Union[str, Path]) -> VibrationSample:
        """
        Load a single vibration CSV file.
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            VibrationSample with signal and metadata
        """
        file_path = Path(file_path)
        
        # Extract condition and axis from path
        # Expected: Data/Condition/Condition_Axis/filename.csv
        parts = file_path.parts
        condition = None
        axis = None
        
        for i, part in enumerate(parts):
            if part in self.FAULT_CONDITIONS:
                condition = part
                # Next part should be Condition_Axis
                if i + 1 < len(parts):
                    axis_part = parts[i + 1]
                    for ax in self.AXES:
                        if axis_part.endswith(f"_{ax}"):
                            axis = ax
                            break
                break
        
        if condition is None:
            raise ValueError(f"Could not determine condition from path: {file_path}")
        if axis is None:
            raise ValueError(f"Could not determine axis from path: {file_path}")
        
        # Read and parse file
        # Header units are Latin-1 encoded (the superscript-2 in "m/s2"); Latin-1 decodes any byte.
        with open(file_path, "r", encoding="latin-1") as f:
            lines = f.readlines()
        
        metadata, data_start = self._parse_metadata(lines)
        signal = self._parse_signal_data(lines, data_start)
        
        if len(signal) == 0:
            raise ValueError(f"No signal data found in file: {file_path}")
        
        # Generate unique file ID
        file_id = f"{condition}_{axis}_{file_path.stem}"
        
        return VibrationSample(
            signal=signal,
            metadata=metadata,
            condition=condition,
            axis=axis,
            file_id=file_id,
            file_path=file_path,
        )
    
    def load_condition(
        self, 
        condition: str, 
        axes: Optional[List[str]] = None
    ) -> List[VibrationSample]:
        """
        Load all samples for a specific fault condition.
        
        Args:
            condition: Fault condition name
            axes: List of axes to load (default: all)
            
        Returns:
            List of VibrationSample objects
        """
        if condition not in self.FAULT_CONDITIONS:
            raise ValueError(
                f"Unknown condition: {condition}. "
                f"Expected one of: {self.FAULT_CONDITIONS}"
            )
        
        axes = axes or self.AXES
        samples = []
        
        condition_dir = self.data_dir / condition
        
        for axis in axes:
            axis_dir = condition_dir / f"{condition}_{axis}"
            if not axis_dir.exists():
                continue
            
            for csv_file in sorted(axis_dir.glob("*.csv")):
                if f"{condition}_{axis}_{csv_file.stem}" in self.exclude_file_ids:
                    continue
                try:
                    sample = self.load_file(csv_file)
                    samples.append(sample)
                except Exception as e:
                    print(f"Warning: Failed to load {csv_file}: {e}")
        
        return samples
    
    def load_all(
        self, 
        conditions: Optional[List[str]] = None,
        axes: Optional[List[str]] = None
    ) -> List[VibrationSample]:
        """
        Load all samples from dataset.
        
        Args:
            conditions: List of conditions to load (default: all)
            axes: List of axes to load (default: all)
            
        Returns:
            List of VibrationSample objects
        """
        conditions = conditions or self.FAULT_CONDITIONS
        samples = []
        
        for condition in conditions:
            condition_samples = self.load_condition(condition, axes)
            samples.extend(condition_samples)
        
        return samples
    
    def get_catalog(self, refresh: bool = False) -> pd.DataFrame:
        """
        Generate catalog of all available data files.
        
        Useful for experiment tracking and data versioning.
        
        Args:
            refresh: Force regeneration of catalog
            
        Returns:
            DataFrame with file metadata
        """
        if self._catalog is not None and not refresh:
            return self._catalog
        
        records = []
        
        for condition in self.FAULT_CONDITIONS:
            for axis in self.AXES:
                axis_dir = self.data_dir / condition / f"{condition}_{axis}"
                if not axis_dir.exists():
                    continue
                
                for csv_file in sorted(axis_dir.glob("*.csv")):
                    try:
                        sample = self.load_file(csv_file)
                        records.append({
                            "file_id": sample.file_id,
                            "condition": condition,
                            "axis": axis,
                            "n_samples": sample.n_samples,
                            "rms": sample.rms,
                            "timestamp": sample.metadata.timestamp,
                            "serial_number": sample.metadata.serial_number,
                            "file_path": str(csv_file),
                        })
                    except Exception as e:
                        records.append({
                            "file_id": f"ERROR_{csv_file.stem}",
                            "condition": condition,
                            "axis": axis,
                            "n_samples": 0,
                            "rms": np.nan,
                            "timestamp": None,
                            "serial_number": None,
                            "file_path": str(csv_file),
                            "error": str(e),
                        })
        
        self._catalog = pd.DataFrame(records)
        return self._catalog
    
    def get_statistics(self) -> Dict:
        """
        Compute summary statistics of dataset.
        
        Returns:
            Dictionary with dataset statistics
        """
        catalog = self.get_catalog()
        
        stats = {
            "total_files": len(catalog),
            "conditions": {},
            "axes": {},
            "signal_lengths": {
                "min": catalog["n_samples"].min(),
                "max": catalog["n_samples"].max(),
                "mean": catalog["n_samples"].mean(),
                "std": catalog["n_samples"].std(),
            },
            "rms_by_condition": {},
        }
        
        for condition in self.FAULT_CONDITIONS:
            cond_data = catalog[catalog["condition"] == condition]
            stats["conditions"][condition] = len(cond_data)
            stats["rms_by_condition"][condition] = {
                "mean": cond_data["rms"].mean(),
                "std": cond_data["rms"].std(),
            }
        
        for axis in self.AXES:
            stats["axes"][axis] = len(catalog[catalog["axis"] == axis])
        
        return stats


def load_exclusions(config_path: Union[str, Path, None] = None) -> List[str]:
    """
    Read the list of excluded file_ids from configs/data_quality.yaml.

    Args:
        config_path: Path to the YAML file. Defaults to
            <repo>/configs/data_quality.yaml.

    Returns:
        List of file_ids to pass as ``exclude_file_ids``.
    """
    import yaml

    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "data_quality.yaml"
    config_path = Path(config_path)
    if not config_path.exists():
        return []
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return [entry["file_id"] for entry in cfg.get("exclude", []) or []]


def load_triaxial_sample(
    loader: VibrationDataLoader,
    condition: str,
    file_pattern: str
) -> Dict[str, VibrationSample]:
    """
    Load matching X, Y, Z samples for triaxial analysis.
    
    Args:
        loader: VibrationDataLoader instance
        condition: Fault condition
        file_pattern: Filename pattern (e.g., "M(1)")
        
    Returns:
        Dictionary with axis -> VibrationSample mapping
    """
    samples = {}
    
    for axis in loader.AXES:
        axis_dir = loader.data_dir / condition / f"{condition}_{axis}"
        matching = list(axis_dir.glob(f"{file_pattern}.csv"))
        
        if matching:
            samples[axis] = loader.load_file(matching[0])
    
    return samples
