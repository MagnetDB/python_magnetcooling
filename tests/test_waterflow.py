"""Tests for WaterFlow hysteresis configuration"""

import json

import numpy as np
import pytest

from python_magnetcooling.waterflow import WaterFlow

BASE = {
    "Vp0": {"value": 1000, "unit": "rpm"},
    "Vpmax": {"value": 2840, "unit": "rpm"},
    "F0": {"value": 0, "unit": "l/s"},
    "Fmax": {"value": 61.7, "unit": "l/s"},
    "Pmax": {"value": 22, "unit": "bar"},
    "Pmin": {"value": 4, "unit": "bar"},
    "Imax": {"value": 28000, "unit": "A"},
}


def _write(tmp_path, hysteresis):
    path = tmp_path / "flow.json"
    path.write_text(json.dumps({**BASE, "hysteresis": hysteresis}))
    return path


def test_from_file_rejects_scalar_thresholds(tmp_path):
    """Scalar thresholds have no ascending/descending meaning"""
    path = _write(
        tmp_path,
        {"thresholds": [5, 10, 15], "low_values": [1, 2, 3], "high_values": [2, 3, 4]},
    )
    with pytest.raises(ValueError, match="pairs"):
        WaterFlow.from_file(str(path))


def test_from_file_pairs_round_trip(tmp_path):
    """Pairs load as tuples and survive to_file/from_file"""
    hyst = {
        "thresholds": [[3, 2], [8, 6]],
        "low_values": [100, 200],
        "high_values": [200, 300],
    }
    flow = WaterFlow.from_file(str(_write(tmp_path, hyst)))
    assert flow.hysteresis_thresholds == [(3, 2), (8, 6)]

    out = tmp_path / "out.json"
    flow.to_file(str(out))
    again = WaterFlow.from_file(str(out))
    np.testing.assert_array_equal(
        again.debitbrut(np.array([0.0, 9.0, 0.0])), flow.debitbrut(np.array([0.0, 9.0, 0.0]))
    )
