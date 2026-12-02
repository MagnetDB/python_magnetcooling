"""Tests for the Feel++ adapter (feelpp.FeelppThermalHydraulicAdapter).

gradHZ / gradHZH setups have a Tw table per channel and no dTw parameter: the
per-channel updates must not depend on a dTw list, and the outlet temperature
guess comes from the table.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from python_magnetcooling.channel import ChannelOutput
from python_magnetcooling.feelpp import FeelppThermalHydraulicAdapter
from python_magnetcooling.thermohydraulics import (
    ThermalHydraulicCalculator,
    ThermalHydraulicOutput,
)

T_IN = 277.15


def _adapter():
    return FeelppThermalHydraulicAdapter(ThermalHydraulicCalculator())


def _output(heat_coeffs, rises=None):
    """Thermal-hydraulic output with one channel per heat coefficient."""
    channels = []
    for i, h in enumerate(heat_coeffs):
        dist = rises[i] if rises else None
        rise = sum(dist) if dist else 10.0
        channels.append(
            ChannelOutput(
                velocity=10.0,
                flow_rate=1e-3,
                friction_factor=0.02,
                temp_inlet=T_IN,
                temp_outlet=T_IN + rise,
                temp_rise=rise,
                temp_mean=T_IN + rise / 2,
                heat_coeff=h,
                temp_rise_distribution=dist,
            )
        )
    return ThermalHydraulicOutput(
        channels=channels, total_flow_rate=2e-3, outlet_temp_mixed=T_IN + 5, total_power=1e6
    )


def _tw_table(path, values):
    pd.DataFrame({"Z": [-0.1, 0.0, 0.1][: len(values)], "Tw": values}).to_csv(path, index=False)
    return {"filename": f"$cfgdir/{path.name}"}


def test_gradhz_updates_hw_and_tw_tables(tmp_path):
    """Without dTw parameters, every channel still gets its hw and its Tw table."""
    names = ["A_Slit1", "A_Slit2"]
    parameters = {f"Tw_{n}": _tw_table(tmp_path / f"Tw_{n}.csv", [T_IN] * 3) for n in names}
    p_params = {"hwH": [f"hw_{n}" for n in names], "TwH": [f"Tw_{n}" for n in names]}
    output = _output([50e3, 60e3], rises=[[2.0, 3.0], [1.0, 4.0]])

    updates = _adapter()._extract_parameter_updates(
        output, p_params, SimpleNamespace(cooling="gradHZ"), parameters, str(tmp_path)
    )

    assert updates == {"hw_A_Slit1": 50e3, "hw_A_Slit2": 60e3}
    tw1 = pd.read_csv(tmp_path / "Tw_A_Slit1.csv")["Tw"].tolist()
    tw2 = pd.read_csv(tmp_path / "Tw_A_Slit2.csv")["Tw"].tolist()
    assert tw1 == pytest.approx([T_IN, T_IN + 2.0, T_IN + 5.0])
    assert tw2 == pytest.approx([T_IN, T_IN + 1.0, T_IN + 5.0])


def test_gradh_updates_dtw_and_hw():
    """gradH: one dTw and one hw per channel, matched by index."""
    p_params = {"dTwH": ["dTw_C1", "dTw_C2"], "hwH": ["hw_C1", "hw_C2"]}

    updates = _adapter()._extract_parameter_updates(
        _output([50e3, 60e3]), p_params, SimpleNamespace(cooling="gradH")
    )

    assert updates == {"dTw_C1": 10.0, "dTw_C2": 10.0, "hw_C1": 50e3, "hw_C2": 60e3}


def test_gradhz_outlet_guess_from_tw_table(tmp_path):
    """The outlet guess is the last row of the Tw table (previous outlet)."""
    parameters = {
        "Tw_A_Slit1": _tw_table(tmp_path / "Tw_A_Slit1.csv", [T_IN, T_IN + 2.0, T_IN + 7.0]),
        "hw_A_Slit1": 55e3,
        "Dh_A_Slit1": 2e-3,
        "Sh_A_Slit1": 4e-4,
        "Zmin_A_Slit1": -0.3,
        "Zmax_A_Slit1": 0.3,
    }
    p_params = {
        "Dh": ["Dh_A_Slit1"],
        "Sh": ["Sh_A_Slit1"],
        "TwH": ["Tw_A_Slit1"],
        "dTwH": [],
        "hwH": ["hw_A_Slit1"],
        "ZmaxH": ["Zmax_A_Slit1"],
    }
    waterflow = SimpleNamespace(pressure=lambda i: 20.0, pressure_drop=lambda i: 10.0)
    targets = {"I": {"waterflow": waterflow, "fuzzy": 1.0, "relax": 0.0}}
    dict_df = {"I": {"Flux": pd.DataFrame({"A_Slit1": [1e5]})}}
    args = SimpleNamespace(cooling="gradHZ", heatcorrelation="Montgomery", friction="Constant")

    inputs = _adapter()._build_input_from_feelpp(
        "I", dict_df, p_params, parameters, targets, args, str(tmp_path), 33000.0
    )

    (channel,) = inputs.channels
    assert channel.temp_inlet == pytest.approx(T_IN)
    assert channel.temp_outlet_guess == pytest.approx(T_IN + 7.0)
    assert channel.heat_coeff_guess == pytest.approx(55e3)
