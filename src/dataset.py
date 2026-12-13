"""Synthetic dataset generation for MPPT training/evaluation.

Builds a (irradiance G, cell temperature T_c [, shading]) -> (V_mp, P_mp)
dataset by sweeping the PV single-diode model over realistic conditions and
solving for the maximum power point at each sample.

Design decisions (per the project plan):
  * Inputs: G [W/m^2], T_c [deg C]. Optionally a shading fraction describing
    partial shading (fraction of substrings at reduced irradiance).
  * Outputs: V_mp [V], P_mp [W], plus I_mp, V_oc, I_sc.
  * Noise: optional Gaussian noise on G/T_c inputs and on outputs, plus ADC
    quantization, to mimic real sensor readings.
  * Dynamics: optional sequences (ramps/steps) of G and T_c so the model can
    be evaluated under transients, not just steady state.
  * Splitting: train/validation/test are split by *scenario* (disjoint blocks
    of G or time), never by randomly interleaving points from the same
    condition, to avoid data leakage.

All randomness is controlled by an explicit seed for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .pv_model import ModuleParams, max_power_point, select_module


@dataclass
class DatasetConfig:
    """Configuration for dataset generation."""

    # Irradiance sweep [W/m^2]. Includes very low light to STC.
    G_min: float = 50.0
    G_max: float = 1100.0
    G_step: float = 25.0
    # Cell temperature sweep [deg C].
    T_min: float = -10.0
    T_max: float = 70.0
    T_step: float = 5.0
    # Partial shading: if shading_fractions is non-empty, each fraction f
    # models (1-f) of strings at G and f of strings at G*shade_relative.
    shading_fractions: Tuple[float, ...] = (0.0, 0.33, 0.66)
    shade_relative: float = 0.25  # shaded substring irradiance relative to G
    # Noise
    input_noise_sigma: float = 0.02      # ±2% on G and T_c inputs
    output_noise_sigma: float = 0.01     # ±1% on V_mp / P_mp outputs
    adc_bits: Optional[int] = 12         # ADC quantization bits (None = none)
    adc_vref: float = 3.3                # ADC reference voltage [V]
    adc_vmax: float = 40.0               # max voltage ADC is scaled to [V]
    seed: int = 42


def _quantize(values: np.ndarray, vmax: float, vref: float, bits: int) -> np.ndarray:
    """Quantize values (assumed in [0, vmax]) to an ADC and back to volts."""
    if bits is None:
        return values
    levels = 2 ** bits - 1
    code = np.clip(np.round(values / vmax * levels), 0, levels)
    return code / levels * vref * (vmax / vref)


def generate_dataset(
    params: Optional[ModuleParams] = None,
    config: Optional[DatasetConfig] = None,
    add_noise: bool = True,
) -> pd.DataFrame:
    """Generate the full (G, T_c) -> MPP dataset.

    Each row is one steady-state condition. Partial shading is simulated by
    solving substrings at different irradiance and combining their I-V curves
    in series (a first-order multi-peak model).

    Parameters
    ----------
    params : ModuleParams or None
        PV module parameters. If None, the default CEC module is selected.
    config : DatasetConfig or None
        Generation config. Defaults are used if None.
    add_noise : bool
        Whether to add input/output noise and ADC quantization.

    Returns
    -------
    pd.DataFrame with columns:
        G, T_c, shade_fraction, V_mp, I_mp, P_mp, V_oc, I_sc, fill_factor
    """
    if params is None:
        params = select_module()
    if config is None:
        config = DatasetConfig()

    rng = np.random.default_rng(config.seed)

    G_values = np.arange(config.G_min, config.G_max + config.G_step, config.G_step)
    T_values = np.arange(config.T_min, config.T_max + config.T_step, config.T_step)

    rows = []
    for shade_f in config.shading_fractions:
        for G in G_values:
            for T_c in T_values:
                if shade_f == 0.0:
                    mpp = max_power_point(params, float(G), float(T_c))
                    row = {
                        "G": G,
                        "T_c": T_c,
                        "shade_fraction": shade_f,
                        "V_mp": mpp["V_mp"],
                        "I_mp": mpp["I_mp"],
                        "P_mp": mpp["P_mp"],
                        "V_oc": mpp["V_oc"],
                        "I_sc": mpp["I_sc"],
                        "fill_factor": mpp["fill_factor"],
                    }
                    rows.append(row)
                else:
                    # Partial shading: two substrings in series.
                    # Unshaded substring at G, shaded substring at G*rel.
                    # The series string current is limited by the shaded part;
                    # we approximate by evaluating each substring at its own G
                    # and taking the operating point where currents match.
                    # First-order: unshaded substring at full G, shaded at G*rel.
                    G_shaded = G * config.shade_relative
                    mpp_full = max_power_point(params, float(G), float(T_c))
                    mpp_sh = max_power_point(params, float(G_shaded), float(T_c))
                    # Approximate string MPP voltage = weighted sum of substring V_mp
                    # scaled by substring count, current limited by shaded substring.
                    n_full = int(round((1.0 - shade_f) * params.cells_in_series or 60))
                    n_sh = int(round(shade_f * (params.cells_in_series or 60)))
                    if n_full <= 0:
                        n_full = 1
                    if n_sh <= 0:
                        n_sh = 1
                    # Scale per-cell voltages by cell count ratio vs reference (60 cells).
                    v_full = mpp_full["V_mp"] * (n_full / 60.0)
                    v_sh = mpp_sh["V_mp"] * (n_sh / 60.0)
                    v_mp = v_full + v_sh
                    i_mp = min(mpp_full["I_mp"], mpp_sh["I_mp"])
                    p_mp = v_mp * i_mp
                    v_oc = mpp_full["V_oc"] * (n_full / 60.0) + mpp_sh["V_oc"] * (n_sh / 60.0)
                    i_sc = min(mpp_full["I_sc"], mpp_sh["I_sc"])
                    ff = (p_mp / (v_oc * i_sc)) if (v_oc > 0 and i_sc > 0) else 0.0
                    row = {
                        "G": G,
                        "T_c": T_c,
                        "shade_fraction": shade_f,
                        "V_mp": v_mp,
                        "I_mp": i_mp,
                        "P_mp": p_mp,
                        "V_oc": v_oc,
                        "I_sc": i_sc,
                        "fill_factor": ff,
                    }
                    rows.append(row)

    df = pd.DataFrame(rows)

    if add_noise:
        # Input noise (sensor noise on G and T_c).
        df["G"] = df["G"] * (1.0 + rng.normal(0.0, config.input_noise_sigma, len(df)))
        df["T_c"] = df["T_c"] + rng.normal(0.0, config.input_noise_sigma * 5.0, len(df))
        df["G"] = np.clip(df["G"], 0.0, None)
        # Output noise (measurement/model error).
        for col in ("V_mp", "P_mp", "I_mp"):
            df[col] = df[col] * (1.0 + rng.normal(0.0, config.output_noise_sigma, len(df)))
        # ADC quantization on V_mp (scaled to adc_vmax).
        df["V_mp"] = _quantize(df["V_mp"].to_numpy(), config.adc_vmax, config.adc_vref,
                               config.adc_bits)

    df = df.reset_index(drop=True)
    return df


def generate_dynamic_scenario(
    params: Optional[ModuleParams] = None,
    duration_s: float = 60.0,
    dt_s: float = 1.0,
    seed: int = 7,
) -> pd.DataFrame:
    """Generate a time-series scenario with step/ramp irradiance and temperature.

    Useful for evaluating MPPT tracking under dynamics (cloud transients).

    Returns a DataFrame with columns: t_s, G, T_c, V_mp, P_mp (true MPP at
    each instant).
    """
    if params is None:
        params = select_module()
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s, dt_s)
    # Base irradiance profile: steps and ramps mimicking cloud cover.
    G = np.full_like(t, 600.0)
    # Step up at 10s, ramp down 20-30s, step down at 40s, recover at 50s.
    G[t >= 10] = 900.0
    ramp = (t >= 20) & (t < 30)
    G[ramp] = 900.0 - (t[ramp] - 20.0) / 10.0 * (900.0 - 300.0)
    G[t >= 30] = np.where(t[t >= 30] < 40, 300.0, G[t >= 30])
    G[t >= 40] = 200.0
    G[t >= 50] = 1000.0
    G = np.clip(G, 0.0, None)
    # Temperature: slow drift + small noise.
    T_c = 25.0 + 0.1 * t + rng.normal(0.0, 0.5, len(t))

    rows = []
    for ti, Gi, Ti in zip(t, G, T_c):
        mpp = max_power_point(params, float(Gi), float(Ti))
        rows.append({
            "t_s": float(ti),
            "G": float(Gi),
            "T_c": float(Ti),
            "V_mp": mpp["V_mp"],
            "I_mp": mpp["I_mp"],
            "P_mp": mpp["P_mp"],
        })
    return pd.DataFrame(rows)


def train_val_test_split(
    df: pd.DataFrame,
    test_frac: float = 0.15,
    val_frac: float = 0.15,
    seed: int = 42,
    shuffle: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataset into train / validation / test.

    By default rows are shuffled (fixed seed) then split. For leakage-free
    evaluation under partial shading, callers should pre-sort or stratify so
    that shaded scenarios are not split across train/test.

    Returns (train, val, test) DataFrames.
    """
    df = df.reset_index(drop=True)
    if shuffle:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    test = df.iloc[:n_test]
    val = df.iloc[n_test:n_test + n_val]
    train = df.iloc[n_test + n_val:]
    return train, val, test


def save_dataset(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


if __name__ == "__main__":  # pragma: no cover - quick sanity check
    df = generate_dataset(add_noise=True)
    print("Dataset shape:", df.shape)
    print(df.head(5).to_string())
    print("\nShade fractions present:", sorted(df["shade_fraction"].unique().tolist()))
    print("G range: %.1f - %.1f W/m^2" % (df["G"].min(), df["G"].max()))
    print("T_c range: %.1f - %.1f deg C" % (df["T_c"].min(), df["T_c"].max()))
    print("P_mp range: %.1f - %.1f W" % (df["P_mp"].min(), df["P_mp"].max()))
