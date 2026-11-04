"""Loader: header parsing, path conventions, exclusions, error cases."""

from datetime import datetime

import numpy as np
import pytest

from src.data import VibrationDataLoader, load_exclusions
from tests.conftest import CONDITIONS, write_sensor_csv


def _loader_with_file(tmp_path, signal, **kw):
    for c in CONDITIONS:
        (tmp_path / "Data" / c).mkdir(parents=True, exist_ok=True)
    path = write_sensor_csv(tmp_path / "Data" / "Wear" / "Wear_Z" / "M(1).csv", signal,
                            datetime(2017, 4, 24, 3, 2, 1), **kw)
    return VibrationDataLoader(tmp_path / "Data"), path


def test_header_parsing(tmp_path):
    loader, path = _loader_with_file(tmp_path, np.arange(10.0), channel=1)
    s = loader.load_file(path)
    m = s.metadata
    assert (s.condition, s.axis, s.file_id) == ("Wear", "Z", "Wear_Z_M(1)")
    assert m.com_port == 5 and m.node_id == 264 and m.serial_number == "2419-0264"
    assert m.timestamp == datetime(2017, 4, 24, 3, 2, 1)
    assert m.channel == 1 and m.slope == pytest.approx(0.128192) and m.offset == pytest.approx(-259.011)
    np.testing.assert_allclose(s.signal, np.arange(10.0))


def test_excel_padded_header(tmp_path):
    """Wear_Z_M(1) in the real data has trailing commas on every header line."""
    loader, path = _loader_with_file(tmp_path, np.ones(20), channel=1, trailing_commas=True)
    s = loader.load_file(path)
    assert s.metadata.timestamp == datetime(2017, 4, 24, 3, 2, 1)
    assert s.metadata.channel == 1
    assert s.n_samples == 20


def test_empty_signal_raises(tmp_path):
    loader, path = _loader_with_file(tmp_path, [])
    with pytest.raises(ValueError, match="No signal data"):
        loader.load_file(path)


def test_bad_path_raises(tmp_path):
    loader, _ = _loader_with_file(tmp_path, np.ones(5))
    p = write_sensor_csv(tmp_path / "Data" / "Wear" / "Wear_Q" / "M(1).csv", np.ones(5), datetime(2017, 1, 1))
    with pytest.raises(ValueError, match="axis"):
        loader.load_file(p)


def test_missing_condition_dirs(tmp_path):
    (tmp_path / "Data" / "Ideal").mkdir(parents=True)
    with pytest.raises(ValueError, match="Missing condition"):
        VibrationDataLoader(tmp_path / "Data")
    with pytest.raises(FileNotFoundError):
        VibrationDataLoader(tmp_path / "nope")


def test_load_all_counts(synthetic_samples):
    assert len(synthetic_samples) == 4 * 3 * 8
    assert {s.condition for s in synthetic_samples} == set(CONDITIONS)
    assert {s.axis for s in synthetic_samples} == {"X", "Y", "Z"}


def test_exclusions(synthetic_data_dir):
    loader = VibrationDataLoader(synthetic_data_dir, exclude_file_ids=["Wear_Y_M(3)"])
    ids = {s.file_id for s in loader.load_all()}
    assert "Wear_Y_M(3)" not in ids and "Wear_X_M(3)" in ids
    assert len(ids) == 4 * 3 * 8 - 1


def test_repo_exclusion_config():
    assert "Wear_Y_M(11)" in load_exclusions()
