"""Unit tests for pv_model.py."""

import numpy as np
import pytest

from src.pv_model import (
    ModuleParams,
    calcparams_desoto,
    max_power_point,
    pv_current_at_voltage,
    select_module,
    thermal_voltage,
)


@pytest.fixture
def params():
    return select_module()


def test_thermal_voltage_positive():
    vt = thermal_voltage(25.0)
    assert vt > 0
    assert np.isclose(vt, 0.02569, atol=1e-4)


def test_select_module_has_required_params(params):
    assert params.name
    assert params.I_L_ref > 0
    assert params.I_o_ref > 0
    assert params.R_s > 0
    assert params.R_sh_ref > 0
    assert params.nNsVth > 0
    assert params.cells_in_series is not None and params.cells_in_series > 0


def test_stc_matches_datasheet(params):
    """The JA Solar 300 W module: Vmp~32.26, Imp~9.3, Pmp~300, Voc~39.85, Isc~9.75."""
    mpp = max_power_point(params, G=1000.0, T_c=25.0)
    assert np.isclose(mpp["V_oc"], 39.85, atol=0.5), mpp["V_oc"]
    assert np.isclose(mpp["I_sc"], 9.75, atol=0.3), mpp["I_sc"]
    assert np.isclose(mpp["V_mp"], 32.26, atol=0.5), mpp["V_mp"]
    assert np.isclose(mpp["I_mp"], 9.3, atol=0.3), mpp["I_mp"]
    assert np.isclose(mpp["P_mp"], 300.0, atol=5.0), mpp["P_mp"]
    assert 0.6 < mpp["fill_factor"] < 0.85


def test_irradiance_scaling(params):
    """P_mp should scale roughly linearly with irradiance at fixed temperature."""
    p_stc = max_power_point(params, G=1000.0, T_c=25.0)["P_mp"]
    p_half = max_power_point(params, G=500.0, T_c=25.0)["P_mp"]
    ratio = p_half / p_stc
    assert 0.4 < ratio < 0.7, ratio  # roughly half, slightly less due to fill factor


def test_temperature_scaling(params):
    """Higher temperature should reduce V_mp and P_mp."""
    m_cold = max_power_point(params, G=1000.0, T_c=15.0)
    m_hot = max_power_point(params, G=1000.0, T_c=60.0)
    assert m_hot["V_mp"] < m_cold["V_mp"]
    assert m_hot["P_mp"] <= m_cold["P_mp"]


def test_zero_irradiance_zero_power(params):
    mpp = max_power_point(params, G=0.0, T_c=25.0)
    assert mpp["P_mp"] == 0.0
    assert mpp["V_mp"] == 0.0
    assert mpp["I_mp"] == 0.0


def test_current_at_voltage(params):
    """At V=0 current should be ~I_sc; at V=Voc current ~0."""
    mpp = max_power_point(params, G=1000.0, T_c=25.0)
    i_sc = pv_current_at_voltage(params, 1000.0, 25.0, 0.0)
    assert np.isclose(i_sc, mpp["I_sc"], atol=0.2), i_sc
    i_oc = pv_current_at_voltage(params, 1000.0, 25.0, mpp["V_oc"])
    assert i_oc < 0.05, i_oc


def test_calcparams_desoto_shapes(params):
    I_L, I_0, R_s, R_sh, nNsVth = calcparams_desoto(params, 1000.0, 25.0)
    assert I_L > 0 and I_0 > 0 and R_s > 0 and R_sh > 0 and nNsVth > 0
    # nNsVth should scale roughly with absolute temperature.
    _, _, _, _, nn_hot = calcparams_desoto(params, 1000.0, 60.0)
    _, _, _, _, nn_cold = calcparams_desoto(params, 1000.0, 10.0)
    assert nn_hot > nn_cold


def test_module_params_to_dict(params):
    d = params.to_dict()
    for key in ("name", "I_L_ref", "I_o_ref", "R_s", "R_sh_ref", "nNsVth"):
        assert key in d


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
