"""Baseline MPPT algorithms: Perturb & Observe (P&O) and Incremental Conductance (IncCond).

Both algorithms operate on discrete samples (V_k, I_k) of the PV array and
produce a requested PV voltage setpoint. The caller (a DC-DC converter
controller) then adjusts duty cycle to move the operating point toward that
voltage.

Design notes (per project plan):
  * P&O perturbs voltage by a fixed step and observes power change. Simple but
    oscillates around MPP and can track a local (not global) peak under shade.
  * IncCond uses dP/dV = 0 <=> dI/dV = -I/V. Faster convergence, less steady
    oscillation, but more complex and sensitive to noise when dV -> 0.
  * Step size: a small fraction (0.5-2%) of nominal V_mp. Too large ->
    instability/overshoot; too small -> slow tracking.
  * A minimum irradiance threshold disables MPPT in very low light.
  * A deadband prevents chattering at the MPP.

All voltages in [V], currents in [A], power in [W].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class MPPTConfig:
    """Shared configuration for baseline MPPT algorithms."""

    v_nominal: float = 32.0          # nominal V_mp [V] for step-size scaling
    step_frac: float = 0.01          # step as fraction of v_nominal
    min_step: float = 0.05           # absolute minimum step [V]
    max_step: float = 1.0            # absolute maximum step [V]
    sampling_hz: float = 100.0       # control sampling rate [Hz]
    min_irradiance: float = 50.0     # below this, MPPT disabled [W/m^2]
    deadband_power_frac: float = 0.001  # |dP|/P below this -> hold (P&O)
    # IncCond conductance tolerance (|dI/dV + I/V| below this -> hold)
    inc_cond_tol: float = 1e-4
    # Direction state: +1 = increasing V, -1 = decreasing V, 0 = hold/start
    start_direction: int = 1


class PerturbObserve:
    """Perturb & Observe MPPT.

    At each sample:
        P_k = V_k * I_k
        if |P_k - P_prev| > deadband:
            if P_k > P_prev: keep direction
            else:            reverse direction
        V_set = V_k + direction * step
    """

    def __init__(self, config: Optional[MPPTConfig] = None):
        self.cfg = config or MPPTConfig()
        self.step = max(
            self.cfg.min_step,
            min(self.cfg.max_step, self.cfg.step_frac * self.cfg.v_nominal),
        )
        self.direction = self.cfg.start_direction
        self.prev_V: Optional[float] = None
        self.prev_P: Optional[float] = None
        self.enabled = True

    def reset(self) -> None:
        self.direction = self.cfg.start_direction
        self.prev_V = None
        self.prev_P = None

    def disable(self, reason: str = "") -> None:
        self.enabled = False

    def enable(self) -> None:
        self.enabled = True

    def step_update(
        self,
        V: float,
        I: float,
        irradiance: Optional[float] = None,
    ) -> Tuple[float, dict]:
        """Return (V_setpoint, info) for the next operating point.

        info contains: power, direction, stepped (bool), enabled.
        """
        info = {
            "power": V * I,
            "direction": self.direction,
            "stepped": False,
            "enabled": self.enabled,
            "reason": "",
        }
        P = V * I

        # Disable in very low light.
        if irradiance is not None and irradiance < self.cfg.min_irradiance:
            self.enabled = False
            info["enabled"] = False
            info["reason"] = "low_irradiance"
            return V, info
        self.enabled = True

        if self.prev_V is None:
            # First sample: take a small step in the start direction.
            self.prev_V = V
            self.prev_P = P
            info["stepped"] = True
            return V + self.direction * self.step, info

        dP = P - self.prev_P
        dV = V - self.prev_V

        if abs(dP) > self.cfg.deadband_power_frac * max(abs(self.prev_P), 1e-6):
            if dP > 0:
                # Power improved: keep moving in same direction.
                pass
            else:
                # Power worsened: reverse direction.
                self.direction = -self.direction
            info["stepped"] = True
        else:
            # Within deadband: hold direction (small oscillation around MPP).
            info["stepped"] = False

        self.prev_V = V
        self.prev_P = P
        info["direction"] = self.direction
        return V + self.direction * self.step, info


class IncrementalConductance:
    """Incremental Conductance MPPT.

    At MPP, dP/dV = 0  <=>  I + V*(dI/dV) = 0  <=>  dI/dV = -I/V.

    Each sample computes incremental conductance inc = (I_k - I_prev)/(V_k -
    V_prev) and compares to -I_k/V_k:
        inc > -I/V  =>  V < V_mp  => increase V
        inc < -I/V  =>  V > V_mp  => decrease V
        |inc + I/V| < tol => at MPP => hold
    """

    def __init__(self, config: Optional[MPPTConfig] = None):
        self.cfg = config or MPPTConfig()
        self.step = max(
            self.cfg.min_step,
            min(self.cfg.max_step, self.cfg.step_frac * self.cfg.v_nominal),
        )
        self.prev_V: Optional[float] = None
        self.prev_I: Optional[float] = None
        self.enabled = True
        self.step_update_direction: int = 0

    def reset(self) -> None:
        self.prev_V = None
        self.prev_I = None
        self.step_update_direction = 0

    def disable(self, reason: str = "") -> None:
        self.enabled = False

    def enable(self) -> None:
        self.enabled = True

    def step_update(
        self,
        V: float,
        I: float,
        irradiance: Optional[float] = None,
    ) -> Tuple[float, dict]:
        """Return (V_setpoint, info) for the next operating point.

        info contains: power, inc_cond, neg_inv_v, diff, stepped, enabled.
        """
        P = V * I
        stepped = False
        direction = self.step_update_direction
        inc = 0.0
        neg_inv_v = 0.0
        diff = 0.0

        if irradiance is not None and irradiance < self.cfg.min_irradiance:
            self.enabled = False
            return V, {
                "power": P, "direction": direction,
                "inc_cond": inc, "neg_inv_v": neg_inv_v, "diff": diff,
                "stepped": False, "enabled": False, "reason": "low_irradiance",
            }
        self.enabled = True

        if self.prev_V is None or abs(V - self.prev_V) < 1e-6:
            # Not enough movement to compute a slope; take a small step.
            self.prev_V = V
            self.prev_I = I
            return (
                V + self.cfg.start_direction * self.step,
                {
                    "power": P, "direction": self.cfg.start_direction,
                    "inc_cond": inc, "neg_inv_v": neg_inv_v, "diff": diff,
                    "stepped": True, "enabled": True, "reason": "",
                },
            )

        dI = I - self.prev_I
        dV = V - self.prev_V
        inc = dI / dV  # incremental conductance dI/dV
        neg_inv_v = -I / V if V != 0 else 0.0
        diff = inc - neg_inv_v  # dI/dV - (-I/V); zero at MPP

        if abs(diff) > self.cfg.inc_cond_tol:
            if diff > 0:
                # dI/dV > -I/V  => operating below V_mp => increase V
                direction = +1
            else:
                # dI/dV < -I/V  => operating above V_mp => decrease V
                direction = -1
            stepped = True
        else:
            stepped = False
            direction = 0

        self.step_update_direction = direction
        self.prev_V = V
        self.prev_I = I
        return (
            V + direction * self.step,
            {
                "power": P, "direction": direction,
                "inc_cond": inc, "neg_inv_v": neg_inv_v, "diff": diff,
                "stepped": stepped, "enabled": True, "reason": "",
            },
        )
