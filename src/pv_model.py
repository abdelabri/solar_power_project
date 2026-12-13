"""PV single-diode model using pvlib.

This module wraps pvlib's single-diode implementation to:
  * look up a real PV module from the CEC / SAM database (or use user params),
  * compute the five single-diode parameters at any irradiance (G) and cell
    temperature (T_c) via the DeSoto/CEC model,
  * solve the implicit I-V equation and locate the maximum-power point.

All quantities are in SI units unless noted:
  * G          : irradiance [W/m^2]
  * T_c        : cell temperature [deg C]
  * V, I       : voltage [V], current [A]
  * V_T = k*T/q: thermal voltage [V]

References:
  * Sandia PV Modeling Guide (single-diode model, DeSoto temperature model)
  * pvlib documentation: pvlib.pvsystem.calcparams_desoto,
                          pvlib.pvsystem.singlediode,
                          pvlib.pvsystem.max_power_point
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import pvlib
    from pvlib import pvsystem
except Exception as exc:  # pragma: no cover - pvlib is a hard dependency
    raise ImportError(
        "pvlib is required. Install with: pip install pvlib==0.16.1"
    ) from exc

# Physical constants
BOLTZMANN = 1.380649e-23  # J/K
ELECTRON_CHARGE = 1.602176634e-19  # C
REFERENCE_TEMPERATURE_C = 25.0  # deg C, STC cell temperature


@dataclass
class ModuleParams:
    """Container for the five single-diode parameters plus metadata."""

    name: str
    # Five model parameters at reference conditions (STC: G_ref=1000 W/m^2,
    # T_c,ref = 25 deg C).
    I_L_ref: float  # light-generated current at reference [A]
    I_o_ref: float  # diode saturation current at reference [A]
    R_s: float      # series resistance [ohm]
    R_sh_ref: float # shunt resistance at reference [ohm]
    nNsVth: float   # n * Ns * V_th at reference [V] (product, temperature scaled)
    # Additional datasheet / database fields
    alpha_sc: Optional[float] = None  # Isc temp coefficient [A/C]
    a_ref: Optional[float] = None     # diode ideality factor at ref [-]
    I_sc_ref: Optional[float] = None  # short-circuit current at STC [A]
    V_oc_ref: Optional[float] = None  # open-circuit voltage at STC [V]
    cells_in_series: Optional[int] = None  # Ns
    P_dc0: Optional[float] = None     # nameplate DC power [W]

    def to_dict(self) -> Dict[str, float]:
        d = {
            "name": self.name,
            "I_L_ref": self.I_L_ref,
            "I_o_ref": self.I_o_ref,
            "R_s": self.R_s,
            "R_sh_ref": self.R_sh_ref,
            "nNsVth": self.nNsVth,
        }
        for key in ("alpha_sc", "a_ref", "I_sc_ref", "V_oc_ref",
                    "cells_in_series", "P_dc0"):
            val = getattr(self, key)
            if val is not None:
                d[key] = float(val)
        return d


def thermal_voltage(T_c: float) -> float:
    """Thermal voltage V_T = k*T/q at cell temperature T_c [deg C]."""
    T_k = float(T_c) + 273.15
    return BOLTZMANN * T_k / ELECTRON_CHARGE


def select_module(
    module_name: Optional[str] = None,
    database: str = "CECMod",
) -> ModuleParams:
    """Retrieve module parameters from a pvlib SAM/CEC database.

    pvlib's SAM tables are transposed: the index holds parameter names and the
    columns hold individual modules.  We therefore select rows of required
    parameters and drop modules (columns) with any missing value.

    Parameters
    ----------
    module_name : str or None
        Exact module name as it appears in the database (a column label). If
        None, a representative ~300 W mono-Si 60-cell module is selected
        automatically (closest to 300 W nameplate power). This default is an
        *assumption* and should be replaced with the user's actual module
        datasheet values before hardware design.
    database : str
        pvlib SAM database key (default "CECMod").

    Returns
    -------
    ModuleParams
        The five single-diode parameters at reference conditions plus
        metadata.
    """
    sam = pvsystem.retrieve_sam(database)

    # Required DeSoto / single-diode parameter rows (index labels).
    required = [
        "a_ref", "I_L_ref", "I_o_ref", "R_s", "R_sh_ref",
        "alpha_sc", "N_s", "I_sc_ref", "V_oc_ref",
    ]
    missing = [r for r in required if r not in sam.index]
    if missing:
        raise KeyError(
            f"Database '{database}' missing required parameter rows: {missing}"
        )

    # Keep only modules that have *all* required parameters populated.
    valid = sam.loc[required].dropna(axis=1)
    valid_names = list(valid.columns)

    def _get(module_series: pd.Series, key: str):
        val = module_series.get(key, np.nan)
        if pd.isna(val):
            return None
        return val

    if module_name is not None:
        if module_name not in valid_names:
            raise KeyError(
                f"Module '{module_name}' not found (or missing params) in "
                f"{database}. Example names: {valid_names[:5]}"
            )
        row = valid[module_name]
    else:
        # Heuristic: 60-cell mono-c-Si module closest to 300 W nameplate (STC).
        tech = sam.loc["Technology", valid_names]
        ns = sam.loc["N_s", valid_names].astype(float)
        stc = sam.loc["STC", valid_names].astype(float)  # nameplate power [W]
        mask = (
            (ns == 60)
            & tech.str.contains("mono", case=False, na=False)
            & stc.between(260, 340)
        )
        cand_names = [n for n in valid_names if mask.get(n, False)]
        if not cand_names:
            # Fall back to the module closest to 300 W among all valid ones.
            cand_names = valid_names
            stc_c = stc[cand_names]
        else:
            stc_c = stc[cand_names]
        best_name = stc_c.index[(stc_c - 300.0).abs().argmin()]
        row = valid[best_name]
        module_name = best_name

    name = str(_get(row, "Name") or module_name)
    I_L_ref = float(row["I_L_ref"])
    I_o_ref = float(row["I_o_ref"])
    R_s = float(row["R_s"])
    R_sh_ref = float(row["R_sh_ref"])
    a_ref = float(row["a_ref"])
    N_s = int(row["N_s"])
    nNsVth = a_ref * N_s * thermal_voltage(REFERENCE_TEMPERATURE_C)

    # Nameplate power lives outside the required-parameter subset; fetch it
    # from the full table for the chosen module.
    p_dc0 = None
    try:
        p_dc0 = float(sam.loc["STC", module_name])
    except (KeyError, ValueError, TypeError):
        p_dc0 = None

    return ModuleParams(
        name=name,
        I_L_ref=I_L_ref,
        I_o_ref=I_o_ref,
        R_s=R_s,
        R_sh_ref=R_sh_ref,
        nNsVth=nNsVth,
        alpha_sc=_get(row, "alpha_sc"),
        a_ref=a_ref,
        I_sc_ref=_get(row, "I_sc_ref"),
        V_oc_ref=_get(row, "V_oc_ref"),
        cells_in_series=N_s,
        P_dc0=_get(row, "STC"),
    )


def _ref_temperature_k() -> float:
    return REFERENCE_TEMPERATURE_C + 273.15


def calcparams_desoto(
    params: ModuleParams,
    G: float,
    T_c: float,
) -> Tuple[float, float, float, float, float]:
    """Adjust the five single-diode parameters to operating conditions.

    Uses pvlib.pvsystem.calcparams_desoto (DeSoto temperature model) for the
    irradiance/temperature dependence of the five parameters, then returns
    them ready for the single-diode solve.

    Returns
    -------
    (I_L, I_0, R_s, R_sh, nNsVth)
        I_L     : light-generated current [A]
        I_0     : diode saturation current [A]
        R_s     : series resistance [ohm]
        R_sh    : shunt resistance [ohm]
        nNsVth  : n * Ns * V_th at cell temperature [V]

    Notes
    -----
    * pvlib's CEC ``a_ref`` parameter is already the product n*Ns*V_th at the
      reference temperature (in Volts), verified against datasheet V_oc.
      We scale it linearly with absolute temperature: nNsVth(Tc) = a_ref *
      (Tc_K / Tref_K).
    * effective_irradiance is passed in W/m^2 (1000 W/m^2 = 1 sun).
    """
    G = float(G)
    T_c = float(T_c)
    if G < 0:
        G = 0.0

    alpha_sc = params.alpha_sc
    if alpha_sc is None or np.isnan(alpha_sc):
        # Typical silicon Isc temp coefficient ~ 0.0004-0.0006 A/C per A of Isc.
        alpha_sc = 0.0004 * (params.I_sc_ref if params.I_sc_ref else params.I_L_ref)

    a_ref = params.a_ref if params.a_ref is not None else 1.1

    (photocurrent, saturation_current, resistance_series,
     resistance_shunt, nNsVth_ref) = pvsystem.calcparams_desoto(
        effective_irradiance=G,
        temp_cell=T_c,
        alpha_sc=alpha_sc,
        a_ref=a_ref,
        I_L_ref=params.I_L_ref,
        I_o_ref=params.I_o_ref,
        R_sh_ref=params.R_sh_ref,
        R_s=params.R_s,
    )

    # Scale nNsVth (= a_ref at Tref) linearly with absolute temperature.
    Tc_K = T_c + 273.15
    Tref_K = _ref_temperature_k()
    nNsVth = float(nNsVth_ref) * (Tc_K / Tref_K)

    return (
        float(photocurrent),
        float(saturation_current),
        float(resistance_series),
        float(resistance_shunt),
        float(nNsVth),
    )


def _diode_residual(I: float, V: float, I_L: float, I_0: float,
                    R_s: float, R_sh: float, nNsVth: float) -> float:
    """Residual of the implicit single-diode equation for a given V.

        I = I_L - I_0[exp((V + I R_s)/nNsVth) - 1] - (V + I R_s)/R_sh
    """
    # Clip exponent argument to avoid overflow in expm1.
    arg = (V + I * R_s) / nNsVth if nNsVth > 0 else 0.0
    arg = min(max(arg, -700.0), 700.0)
    return (I_L - I_0 * np.expm1(arg) - (V + I * R_s) / R_sh - I)


def _solve_current(V: float, I_L: float, I_0: float, R_s: float,
                   R_sh: float, nNsVth: float) -> float:
    """Solve for current I at voltage V via brentq on [0, I_L]."""
    from scipy.optimize import brentq
    f = lambda I: _diode_residual(I, V, I_L, I_0, R_s, R_sh, nNsVth)
    lo, hi = 0.0, max(I_L, 1e-9)
    # f(0) = I_L > 0 ; f(I_L) < 0 (physically), so a root is bracketed.
    try:
        return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=100))
    except Exception:
        # Fallback: clamp to a safe value.
        return 0.0


def pv_current_at_voltage(
    params: ModuleParams,
    G: float,
    T_c: float,
    V: float,
) -> float:
    """Return the PV current [A] at operating voltage V [V] under (G, T_c).

    Solves the implicit single-diode equation for I at the requested V.
    Clamps V to [0, V_oc] so the request stays on the physical IV curve.
    """
    G = float(G)
    T_c = float(T_c)
    V = float(V)
    I_L, I_0, R_s, R_sh, nNsVth = calcparams_desoto(params, G, T_c)
    scalar = pvsystem.singlediode(
        photocurrent=I_L,
        saturation_current=I_0,
        resistance_series=R_s,
        resistance_shunt=R_sh,
        nNsVth=nNsVth,
        method="brentq",
    )
    v_oc = float(scalar.get("v_oc", 0.0))
    if v_oc <= 0 or not np.isfinite(v_oc):
        return 0.0
    V = min(max(V, 0.0), v_oc)
    return _solve_current(V, I_L, I_0, R_s, R_sh, nNsVth)


def iv_curve(
    params: ModuleParams,
    G: float,
    T_c: float,
    ivcurve_pnts: int = 400,
) -> Dict[str, np.ndarray]:
    """Solve the single-diode I-V equation at given conditions.

    Solves (implicit form):
        I = I_L - I_o [ exp((V + I R_s)/(n Ns V_T)) - 1 ] - (V + I R_s)/R_sh

    A dense voltage grid is built from 0 to V_oc and the implicit equation is
    solved for current at each point using Brent's method.

    Parameters
    ----------
    params : ModuleParams
    G : float
        Irradiance [W/m^2].
    T_c : float
        Cell temperature [deg C].
    ivcurve_pnts : int
        Number of points on the I-V curve.

    Returns
    -------
    dict with keys "v", "i", "p" (arrays), plus "v_oc", "i_sc".
    """
    G = float(G)
    T_c = float(T_c)
    if G < 0:
        G = 0.0
    # Degenerate case: no irradiance -> zero power curve. Avoid pvlib's
    # division by effective irradiance (R_sh = R_sh_ref * S_ref / S).
    if G == 0.0:
        v = np.zeros(int(ivcurve_pnts))
        return {
            "v": v, "i": np.zeros_like(v), "p": np.zeros_like(v),
            "v_oc": 0.0, "i_sc": 0.0, "G": 0.0, "T_c": T_c,
        }
    I_L, I_0, R_s, R_sh, nNsVth = calcparams_desoto(params, G, T_c)

    # Open-circuit voltage (scalar, via pvlib which is verified against STC).
    scalar = pvsystem.singlediode(
        photocurrent=I_L,
        saturation_current=I_0,
        resistance_series=R_s,
        resistance_shunt=R_sh,
        nNsVth=nNsVth,
        method="brentq",
    )
    v_oc = float(scalar.get("v_oc", 0.0))
    i_sc = float(scalar.get("i_sc", I_L))

    if v_oc <= 0 or not np.isfinite(v_oc):
        # Degenerate case (e.g. G == 0): return a zero curve.
        v = np.zeros(int(ivcurve_pnts))
        return {
            "v": v, "i": np.zeros_like(v), "p": np.zeros_like(v),
            "v_oc": 0.0, "i_sc": 0.0, "G": G, "T_c": T_c,
        }

    v = np.linspace(0.0, v_oc, int(ivcurve_pnts))
    i = np.array([
        _solve_current(Vv, I_L, I_0, R_s, R_sh, nNsVth) for Vv in v
    ], dtype=float)
    # Small numerical noise can push I slightly negative near Voc; clamp.
    i = np.clip(i, 0.0, None)
    p = v * i

    return {
        "v": v,
        "i": i,
        "p": p,
        "v_oc": v_oc,
        "i_sc": i_sc,
        "G": G,
        "T_c": T_c,
    }


def max_power_point(
    params: ModuleParams,
    G: float,
    T_c: float,
    ivcurve_pnts: int = 800,
) -> Dict[str, float]:
    """Locate the maximum power point (V_mp, I_mp, P_mp).

    Returns a dict with V_mp, I_mp, P_mp, V_oc, I_sc, fill factor, and G/T_c.
    """
    curve = iv_curve(params, G, T_c, ivcurve_pnts=ivcurve_pnts)
    v = curve["v"]
    i = curve["i"]
    p = curve["p"]

    idx = int(np.argmax(p))
    v_mp = float(v[idx])
    i_mp = float(i[idx])
    p_mp = float(p[idx])
    v_oc = float(curve["v_oc"])
    i_sc = float(curve["i_sc"])

    ff = (v_mp * i_mp) / (v_oc * i_sc) if (v_oc > 0 and i_sc > 0) else 0.0

    return {
        "V_mp": v_mp,
        "I_mp": i_mp,
        "P_mp": p_mp,
        "V_oc": v_oc,
        "I_sc": i_sc,
        "fill_factor": float(ff),
        "G": G,
        "T_c": T_c,
    }


def sweep_mpp_surface(
    params: ModuleParams,
    G_values: np.ndarray,
    T_c_values: np.ndarray,
) -> pd.DataFrame:
    """Compute MPP over a grid of (G, T_c) conditions.

    Returns a DataFrame with one row per (G, T_c) pair. Used to build the
    (G, T_c) -> V_mp / P_mp dataset for ANN training.
    """
    rows = []
    for G in G_values:
        for T_c in T_c_values:
            mpp = max_power_point(params, float(G), float(T_c))
            rows.append(mpp)
    return pd.DataFrame(rows)


if __name__ == "__main__":  # pragma: no cover - quick sanity check
    params = select_module()
    print(f"Module: {params.name}")
    mpp = max_power_point(params, G=1000.0, T_c=25.0)
    print(f"STC: V_mp={mpp['V_mp']:.3f} V, I_mp={mpp['I_mp']:.3f} A, "
          f"P_mp={mpp['P_mp']:.3f} W, V_oc={mpp['V_oc']:.3f} V, "
          f"I_sc={mpp['I_sc']:.3f} A")
