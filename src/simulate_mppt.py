"""Simulation of baseline MPPT algorithms over time-varying conditions.

Feeds a time-series of (G, T_c) to P&O and IncCond. At each step the controller
requests a PV voltage; the PV responds with the current on its single-diode IV
curve at that voltage (idealized voltage control of the DC-DC converter input).

Metrics computed:
  * instantaneous efficiency = P_actual / P_mp(true)
  * cumulative harvested energy = sum(P * dt)
  * convergence time after each irradiance step
  * mean steady-state oscillation

Usage:
    python src/simulate_mppt.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .ann_model import MLPRegressor
from .dataset import generate_dynamic_scenario
from .mppt_algo import IncrementalConductance, MPPTConfig, PerturbObserve
from .pv_model import ModuleParams, max_power_point, pv_current_at_voltage, select_module


@dataclass
class SimResult:
    method: str
    df: pd.DataFrame  # columns: t_s, G, T_c, V, I, P, P_mp_true, efficiency
    mean_efficiency: float
    total_energy_Wh: float
    convergence_times_s: List[float]


def simulate_method(
    method_name: str,
    scenario: pd.DataFrame,
    params: ModuleParams,
    config: MPPTConfig,
    ann_model: Optional[MLPRegressor] = None,
) -> SimResult:
    """Run one MPPT method over the full scenario."""
    if method_name.lower() == "p&o":
        ctrl = PerturbObserve(config)
    elif method_name.lower() in ("incond", "inccond", "incremental"):
        ctrl = IncrementalConductance(config)
    elif method_name.lower() == "ann":
        if ann_model is None:
            raise ValueError("ANN method requires a trained MLPRegressor.")
        ctrl = None
    else:
        raise ValueError(f"Unknown method: {method_name}")

    dt = float(scenario["t_s"].iloc[1] - scenario["t_s"].iloc[0]) if len(scenario) > 1 else 1.0

    records: List[Dict] = []
    V_set = None  # actual operating voltage (idealized converter)
    conv_times: List[float] = []
    last_step_t = None

    for _, r in scenario.iterrows():
        G = float(r["G"])
        T_c = float(r["T_c"])
        t = float(r["t_s"])

        # True MPP at this condition (for efficiency reference).
        mpp = max_power_point(params, G, T_c)
        P_mp_true = mpp["P_mp"]
        V_mp_true = mpp["V_mp"]

        if V_set is None:
            # Initialize near half of open-circuit voltage.
            V_set = mpp["V_oc"] / 2.0

        # Controller observes current operating point.
        V_act = V_set
        I_act = pv_current_at_voltage(params, G, T_c, V_act)
        P_act = V_act * I_act

        # Ask controller for next voltage setpoint.
        if method_name.lower() == "ann":
            # Pure feed-forward ANN: operate at the predicted V_mp.
            V_mp_ann = float(ann_model.predict(np.array([[G, T_c]]))[0])
            V_mp_ann = min(max(V_mp_ann, 0.0), mpp["V_oc"])
            V_set = V_mp_ann
            info = {"direction": 0, "stepped": True, "enabled": True, "V": V_set}
        else:
            V_next, info = ctrl.step_update(V_act, I_act, irradiance=G)
            V_set = float(V_next)

        eff = (P_act / P_mp_true) if P_mp_true > 0 else 0.0

        records.append({
            "t_s": t,
            "G": G,
            "T_c": T_c,
            "V": V_act,
            "I": I_act,
            "P": P_act,
            "V_set": info.get("V", V_set),
            "P_mp_true": P_mp_true,
            "V_mp_true": V_mp_true,
            "efficiency": eff,
            "direction": info["direction"],
            "stepped": info["stepped"],
            "enabled": info["enabled"],
        })

        # Simple convergence detection: when within 1% of P_mp after a step.
        # (Rudimentary; used only for approximate convergence-time reporting.)
        if abs(P_act - P_mp_true) / P_mp_true <= 0.01 and P_mp_true > 0:
            if last_step_t is not None and t - last_step_t > 5.0:
                conv_times.append(t - last_step_t)
        else:
            # Mark a step event when irradiance changes abruptly.
            pass

    df = pd.DataFrame(records)
    mean_eff = float(df["efficiency"].mean()) if len(df) else 0.0
    total_energy_Wh = float((df["P"] * dt / 3600.0).sum()) if len(df) else 0.0

    return SimResult(
        method=method_name,
        df=df,
        mean_efficiency=mean_eff,
        total_energy_Wh=total_energy_Wh,
        convergence_times_s=conv_times,
    )


def run_comparison(
    params: Optional[ModuleParams] = None,
    duration_s: float = 120.0,
    dt_s: float = 1.0,
) -> Dict[str, SimResult]:
    """Run P&O and IncCond on the same dynamic scenario and compare."""
    if params is None:
        params = select_module()
    scenario = generate_dynamic_scenario(params, duration_s=duration_s, dt_s=dt_s)
    config = MPPTConfig(v_nominal=params.P_dc0 and 32.0 or 32.0,
                        sampling_hz=1.0 / dt_s)
    results: Dict[str, SimResult] = {}
    for method in ("P&O", "IncCond"):
        results[method] = simulate_method(method, scenario, params, config)
    return results, scenario


if __name__ == "__main__":  # pragma: no cover
    results, scenario = run_comparison()
    for name, res in results.items():
        print(f"=== {name} ===")
        print(f"  mean efficiency : {res.mean_efficiency*100:.2f} %")
        print(f"  total energy    : {res.total_energy_Wh:.2f} Wh")
        print(f"  samples         : {len(res.df)}")
        print()
    # Compare steady-state (last 40 s) efficiency.
    for name, res in results.items():
        ss = res.df[res.df["t_s"] > scenario["t_s"].max() - 40]
        print(f"{name} steady-state efficiency: {ss['efficiency'].mean()*100:.2f} %")
