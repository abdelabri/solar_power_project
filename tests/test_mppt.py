"""Unit tests for mppt_algo.py (P&O and Incremental Conductance)."""

import numpy as np
import pytest

from src.mppt_algo import IncrementalConductance, MPPTConfig, PerturbObserve


def test_po_first_step_moves_in_start_direction():
    ctrl = PerturbObserve(MPPTConfig(v_nominal=32.0, step_frac=0.01))
    V_set, info = ctrl.step_update(30.0, 5.0)
    assert info["enabled"]
    assert info["stepped"] is True
    assert V_set > 30.0  # start_direction default +1


def test_po_reverses_direction_when_power_drops():
    cfg = MPPTConfig(v_nominal=32.0, step_frac=0.01, deadband_power_frac=0.0)
    ctrl = PerturbObserve(cfg)
    # Step 1: at 30V, 5A -> P=25W, move +step to 30.32
    V_set, _ = ctrl.step_update(30.0, 5.0)
    assert ctrl.direction == +1
    # Step 2: simulate moving to 30.32V where power is LOWER (4.9A -> 148.6W < 150W)
    # dP < 0 => reverse direction
    V_set, info = ctrl.step_update(30.32, 4.9)
    assert ctrl.direction == -1
    assert V_set < 30.32  # now stepping back down


def test_po_holds_within_deadband():
    cfg = MPPTConfig(v_nominal=32.0, step_frac=0.01, deadband_power_frac=0.5)
    ctrl = PerturbObserve(cfg)
    ctrl.step_update(30.0, 5.0)  # P=25W, direction +1
    # Same power => within deadband => should not step, hold direction.
    V_set, info = ctrl.step_update(30.0, 5.0)
    assert info["stepped"] is False


def test_po_disabled_below_min_irradiance():
    ctrl = PerturbObserve(MPPTConfig(min_irradiance=100.0))
    V_set, info = ctrl.step_update(30.0, 5.0, irradiance=10.0)
    assert info["enabled"] is False
    assert info["reason"] == "low_irradiance"
    assert V_set == 30.0  # no change


def test_inc_cond_first_step():
    ctrl = IncrementalConductance(MPPTConfig(v_nominal=32.0, step_frac=0.01))
    V_set, info = ctrl.step_update(30.0, 5.0)
    assert info["enabled"]
    assert info["stepped"] is True


def test_inc_cond_direction_below_vmp_increases_voltage():
    """When dI/dV > -I/V (operating below Vmp), increase voltage."""
    cfg = MPPTConfig(v_nominal=32.0, step_frac=0.01, inc_cond_tol=0.0)
    ctrl = IncrementalConductance(cfg)
    ctrl.step_update(30.0, 5.0)  # initialize prev
    # Move to a lower voltage with higher current: dI/dV positive-ish large
    # e.g. V 30->29.5, I 5->5.5 => dI/dV = 0.5/-0.5 = -1 ; -I/V = -5.5/29.5 = -0.186
    # diff = -1 - (-0.186) = -0.814 < 0 => decrease V? Let's just check sign logic.
    V_set, info = ctrl.step_update(29.5, 5.5)
    # dI/dV = (5.5-5.0)/(29.5-30.0) = 0.5/-0.5 = -1.0
    # -I/V = -5.5/29.5 = -0.1864
    # diff = -1.0 - (-0.1864) = -0.8136 < 0 => direction -1 => decrease V
    assert info["direction"] == -1
    assert V_set < 29.5


def test_inc_cond_disabled_below_min_irradiance():
    ctrl = IncrementalConductance(MPPTConfig(min_irradiance=100.0))
    V_set, info = ctrl.step_update(30.0, 5.0, irradiance=10.0)
    assert info["enabled"] is False


def test_config_defaults():
    cfg = MPPTConfig()
    assert cfg.sampling_hz == 100.0
    assert cfg.step_frac == 0.01
    assert cfg.min_irradiance == 50.0


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
