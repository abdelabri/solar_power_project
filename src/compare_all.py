"""Compare P&O, IncCond, and ANN-based MPPT on a shared dynamic scenario.

Generates plots under plots/:
  * mppt_comparison.png  - power vs. time for all three methods
  * efficiency_bar.png   - mean tracking efficiency bar chart
  * iv_curves.png        - sample IV curves at STC and under shade

Usage:
    python src/compare_all.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .ann_model import MLPRegressor, ANNConfig, regression_metrics, tracking_efficiency
from .dataset import generate_dataset, generate_dynamic_scenario, train_val_test_split
from .mppt_algo import MPPTConfig
from .pv_model import (
    ModuleParams, iv_curve, max_power_point, pv_current_at_voltage, select_module,
)
from .simulate_mppt import run_comparison, simulate_method

PLOTS_DIR = Path("plots")


def plot_iv_curves(params: ModuleParams) -> None:
    """Sample IV/PV curves at a few conditions."""
    conditions = [
        (1000.0, 25.0, "STC (1000 W/m^2, 25 C)"),
        (500.0, 25.0, "500 W/m^2, 25 C"),
        (1000.0, 60.0, "1000 W/m^2, 60 C"),
        (200.0, 25.0, "200 W/m^2, 25 C"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for G, Tc, label in conditions:
        curve = iv_curve(params, G, Tc)
        mpp = max_power_point(params, G, Tc)
        axes[0].plot(curve["v"], curve["i"], label=f"{label}")
        axes[0].plot(mpp["V_mp"], mpp["I_mp"], "o")
        axes[1].plot(curve["v"], curve["p"], label=f"{label}")
        axes[1].plot(mpp["V_mp"], mpp["P_mp"], "o")
    axes[0].set_xlabel("Voltage [V]"); axes[0].set_ylabel("Current [A]")
    axes[0].set_title("I-V curves"); axes[0].legend(fontsize=7); axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("Voltage [V]"); axes[1].set_ylabel("Power [W]")
    axes[1].set_title("P-V curves"); axes[1].legend(fontsize=7); axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "iv_curves.png", dpi=150)
    plt.close(fig)


def plot_power_vs_time(results: dict, scenario: pd.DataFrame) -> None:
    """Power vs. time for each MPPT method, with true P_mp reference."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(scenario["t_s"], scenario["P_mp"], "k--", lw=2, label="True P_mp")
    colors = {"P&O": "tab:blue", "IncCond": "tab:orange", "ANN": "tab:green"}
    for name, res in results.items():
        ax.plot(res.df["t_s"], res.df["P"], color=colors.get(name, "gray"),
                lw=1.6, label=f"{name}  (eff={res.mean_efficiency*100:.1f}%)")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Power [W]")
    ax.set_title("MPPT power tracking under dynamic irradiance")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "mppt_comparison.png", dpi=150)
    plt.close(fig)


def plot_efficiency_bar(results: dict) -> None:
    names = list(results.keys())
    effs = [results[n].mean_efficiency * 100 for n in names]
    energies = [results[n].total_energy_Wh for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].bar(names, effs, color=["tab:blue", "tab:orange", "tab:green"])
    axes[0].set_ylim(0, 100); axes[0].set_ylabel("Mean efficiency [%]")
    axes[0].set_title("Mean tracking efficiency")
    for i, v in enumerate(effs):
        axes[0].text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=8)
    axes[1].bar(names, energies, color=["tab:blue", "tab:orange", "tab:green"])
    axes[1].set_ylabel("Energy harvested [Wh]")
    axes[1].set_title("Total harvested energy (scenario)")
    for i, v in enumerate(energies):
        axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "efficiency_bar.png", dpi=150)
    plt.close(fig)


def train_quick_ann(params: ModuleParams) -> MLPRegressor:
    """Train a small ANN on the generated dataset (no noise for speed)."""
    df = generate_dataset(add_noise=False)
    tr, va, te = train_val_test_split(df, test_frac=0.15, val_frac=0.15, seed=42)
    Xtr = tr[["G", "T_c"]].to_numpy(); ytr = tr["V_mp"].to_numpy()
    Xva = va[["G", "T_c"]].to_numpy(); yva = va["V_mp"].to_numpy()
    model = MLPRegressor(ANNConfig(hidden1=16, hidden2=16, max_epochs=600,
                                   patience=60, seed=42))
    model.fit(Xtr, ytr, Xva, yva, verbose=False)
    return model


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    params = select_module()
    print("Module:", params.name)

    # --- IV curves ---
    plot_iv_curves(params)
    print("Saved plots/iv_curves.png")

    # --- Dynamic scenario comparison ---
    scenario = generate_dynamic_scenario(params, duration_s=120.0, dt_s=1.0)
    config = MPPTConfig(v_nominal=32.0, sampling_hz=1.0)
    results, _ = run_comparison(params, duration_s=120.0, dt_s=1.0)

    # ANN method
    ann_model = train_quick_ann(params)
    results["ANN"] = simulate_method("ANN", scenario, params, config, ann_model=ann_model)

    print("\n=== Comparison ===")
    for name, res in results.items():
        print(f"{name:8s}  eff={res.mean_efficiency*100:5.2f}%  "
              f"energy={res.total_energy_Wh:6.2f} Wh  samples={len(res.df)}")

    plot_power_vs_time(results, scenario)
    plot_efficiency_bar(results)
    print("Saved plots/mppt_comparison.png and plots/efficiency_bar.png")

    # ANN test metrics
    df = generate_dataset(add_noise=False)
    tr, va, te = train_val_test_split(df, test_frac=0.2, val_frac=0.15, seed=42)
    Xte = te[["G", "T_c"]].to_numpy(); yte = te["V_mp"].to_numpy()
    y_pred = ann_model.predict(Xte)
    m = regression_metrics(yte, y_pred)
    teff = tracking_efficiency(params, Xte[:, 0], Xte[:, 1], y_pred)
    print(f"\nANN test metrics: MAE={m['MAE']:.3f} V  RMSE={m['RMSE']:.3f} V  R2={m['R2']:.3f}")
    print(f"ANN tracking efficiency: mean={teff['mean_efficiency']*100:.2f}%  "
          f"min={teff['min_efficiency']*100:.2f}%")


if __name__ == "__main__":
    main()
