"""Artificial Neural Network (MLP) to predict the PV maximum-power-point voltage.

Implemented in pure NumPy so training/evaluation runs without TensorFlow.
Architecture:
    inputs (G_norm, T_c_norm) -> Dense(h1, ReLU) -> Dense(h2, ReLU) -> Dense(1, linear) -> V_mp_norm

The trained weights, plus input/output normalization statistics, are saved to a
NumPy .npz file. A separate script (not included here, requires TensorFlow)
converts the Keras equivalent to a TensorFlow Lite flatbuffer and then to a C
array for TensorFlow Lite Micro deployment on an ESP32/STM32.

Design choices (per project plan):
  * Inputs: irradiance G [W/m^2] and cell temperature T_c [deg C].
  * Output: V_mp [V] (the controller controls voltage; duty is derived by the
    feedback loop, not predicted directly).
  * Inputs/outputs are normalized using training-set mean/std (saved and
    re-applied on the MCU).
  * Loss: mean squared error. Metrics: MAE, RMSE, R^2.
  * Optimizer: mini-batch Adam (implemented in NumPy) with early stopping on
    validation loss.
  * Fixed random seeds for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class ANNConfig:
    """Configuration for the MLP ANN."""

    hidden1: int = 16
    hidden2: int = 16
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 1000
    patience: int = 50
    l2_lambda: float = 1e-5
    seed: int = 42
    # Output target: "V_mp" or "P_mp".
    target: str = "V_mp"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)


class MLPRegressor:
    """Two-hidden-layer MLP regressor trained with Adam + early stopping."""

    def __init__(self, config: Optional[ANNConfig] = None):
        self.cfg = config or ANNConfig()
        self._set_seed()
        # Normalization statistics (fit on training data).
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.y_mean: Optional[float] = None
        self.y_std: Optional[float] = None
        # Parameters.
        self.W1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.W2: Optional[np.ndarray] = None
        self.b2: Optional[np.ndarray] = None
        self.W3: Optional[np.ndarray] = None
        self.b3: Optional[np.ndarray] = None
        # History.
        self.history: Dict[str, list] = {"train_loss": [], "val_loss": []}
        self.best_params: Optional[Dict[str, np.ndarray]] = None
        self.best_val_loss: float = float("inf")
        self.best_epoch: int = 0

    def _set_seed(self) -> None:
        _set_seed(self.cfg.seed)

    # ------------------------------------------------------------------ #
    # Normalization
    # ------------------------------------------------------------------ #
    def _fit_normalization(self, X: np.ndarray, y: np.ndarray) -> None:
        self.x_mean = X.mean(axis=0)
        self.x_std = X.std(axis=0)
        self.x_std[self.x_std == 0] = 1.0
        self.y_mean = float(y.mean())
        self.y_std = float(y.std())
        if self.y_std == 0:
            self.y_std = 1.0

    def _normalize_x(self, X: np.ndarray) -> np.ndarray:
        return (X - self.x_mean) / self.x_std

    def _normalize_y(self, y: np.ndarray) -> np.ndarray:
        return (y - self.y_mean) / self.y_std

    def _denormalize_y(self, y_norm: np.ndarray) -> np.ndarray:
        return y_norm * self.y_std + self.y_mean

    # ------------------------------------------------------------------ #
    # Parameters
    # ------------------------------------------------------------------ #
    def _init_params(self, n_in: int, n_out: int) -> None:
        rng = np.random.default_rng(self.cfg.seed)
        # He initialization for ReLU layers.
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, self.cfg.hidden1))
        self.b1 = np.zeros(self.cfg.hidden1)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / self.cfg.hidden1), size=(self.cfg.hidden1, self.cfg.hidden2))
        self.b2 = np.zeros(self.cfg.hidden2)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / self.cfg.hidden2), size=(self.cfg.hidden2, n_out))
        self.b3 = np.zeros(n_out)

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)  # ReLU
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(z2, 0.0)  # ReLU
        out = a2 @ self.W3 + self.b3  # linear output
        cache = {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2}
        return out, cache

    def _loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        mse = float(np.mean((y_pred - y_true) ** 2))
        l2 = self.cfg.l2_lambda * (
            np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2) + np.sum(self.W3 ** 2)
        )
        return mse + l2

    def _backward(
        self, cache: Dict[str, np.ndarray], y_pred: np.ndarray, y_true: np.ndarray
    ) -> Dict[str, np.ndarray]:
        m = y_true.shape[0]
        d_out = (2.0 / m) * (y_pred - y_true)  # dMSE/dout
        dW3 = cache["a2"].T @ d_out + 2 * self.cfg.l2_lambda * self.W3
        db3 = d_out.sum(axis=0)
        da2 = d_out @ self.W3.T
        dz2 = da2 * (cache["z2"] > 0)  # ReLU'
        dW2 = cache["a1"].T @ dz2 + 2 * self.cfg.l2_lambda * self.W2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (cache["z1"] > 0)  # ReLU'
        dW1 = cache["X"].T @ dz1 + 2 * self.cfg.l2_lambda * self.W1
        db1 = dz1.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        verbose: bool = True,
    ) -> Dict[str, list]:
        """Train the network. Returns the loss history."""
        self._fit_normalization(X_train, y_train)
        Xtr = self._normalize_x(X_train)
        ytr = self._normalize_y(y_train)
        Xva = self._normalize_x(X_val)
        yva = self._normalize_y(y_val)

        n_in = Xtr.shape[1]
        self._init_params(n_in, 1)

        # Adam state.
        m = {k: np.zeros_like(v) for k, v in self._param_dict().items()}
        v_ = {k: np.zeros_like(v) for k, v in self._param_dict().items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        global_step = 0

        n = Xtr.shape[0]
        batch_size = min(self.cfg.batch_size, n)
        patience_counter = 0

        for epoch in range(1, self.cfg.max_epochs + 1):
            # Shuffle.
            perm = np.random.permutation(n)
            Xtr_s = Xtr[perm]
            ytr_s = ytr[perm]

            epoch_loss = 0.0
            for start in range(0, n, batch_size):
                global_step += 1
                xb = Xtr_s[start : start + batch_size]
                yb = ytr_s[start : start + batch_size].reshape(-1, 1)
                y_pred, cache = self._forward(xb)
                epoch_loss += self._loss(y_pred, yb) * len(xb)
                grads = self._backward(cache, y_pred, yb)

                # Adam update (in-place so self.W1 etc. are modified).
                t = global_step
                params = self._param_dict()
                for key in params:
                    g = grads[key]
                    m[key] = beta1 * m[key] + (1 - beta1) * g
                    v_[key] = beta2 * v_[key] + (1 - beta2) * (g ** 2)
                    m_hat = m[key] / (1 - beta1 ** t)
                    v_hat = v_[key] / (1 - beta2 ** t)
                    params[key][...] = params[key] - self.cfg.learning_rate * m_hat / (
                        np.sqrt(v_hat) + eps
                    )

            epoch_loss /= n
            self.history["train_loss"].append(epoch_loss)

            # Validation loss.
            y_val_pred, _ = self._forward(Xva)
            val_loss = self._loss(y_val_pred, yva.reshape(-1, 1))
            self.history["val_loss"].append(val_loss)

            if verbose and (epoch % 100 == 0 or epoch == 1):
                print(
                    f"  epoch {epoch:4d}  train_loss={epoch_loss:.6f}  "
                    f"val_loss={val_loss:.6f}"
                )

            # Early stopping.
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.best_params = {k: v.copy() for k, v in self._param_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.patience:
                    if verbose:
                        print(f"  early stopping at epoch {epoch}")
                    break

        # Restore best parameters.
        if self.best_params is not None:
            for key, val in self.best_params.items():
                getattr(self, key)[...] = val
        return self.history

    def _param_dict(self) -> Dict[str, np.ndarray]:
        return {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "W3": self.W3,
            "b3": self.b3,
        }

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target (V_mp or P_mp) for input X (n_samples, 2): [G, T_c]."""
        if self.W1 is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        Xn = self._normalize_x(np.asarray(X, dtype=float))
        out, _ = self._forward(Xn)
        return self._denormalize_y(out.reshape(-1))

    def save(self, path: str) -> None:
        np.savez(
            path,
            W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, W3=self.W3, b3=self.b3,
            x_mean=self.x_mean, x_std=self.x_std,
            y_mean=np.array([self.y_mean]), y_std=np.array([self.y_std]),
        )

    def load(self, path: str) -> "MLPRegressor":
        d = np.load(path)
        self.W1 = d["W1"]; self.b1 = d["b1"]
        self.W2 = d["W2"]; self.b2 = d["b2"]
        self.W3 = d["W3"]; self.b3 = d["b3"]
        self.x_mean = d["x_mean"]; self.x_std = d["x_std"]
        self.y_mean = float(d["y_mean"][0]); self.y_std = float(d["y_std"][0])
        return self


# ----------------------------------------------------------------------- #
# Metrics
# ----------------------------------------------------------------------- #
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_pred - y_true)))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def tracking_efficiency(
    params: ModuleParams,
    G: np.ndarray,
    T_c: np.ndarray,
    V_pred: np.ndarray,
    perturb_frac: float = 0.01,
) -> Dict[str, float]:
    """MPPT efficiency of using predicted V_mp instead of true V_mp.

    For each condition, efficiency = P(V_pred) / P_mp(true). Also reports the
    efficiency when V_pred is perturbed by +/- perturb_frac (to model small
    tracking error).
    """
    from .pv_model import max_power_point, pv_current_at_voltage

    G = np.asarray(G, dtype=float)
    T_c = np.asarray(T_c, dtype=float)
    V_pred = np.asarray(V_pred, dtype=float)
    effs = []
    effs_hi = []
    effs_lo = []
    for g, tc, vp in zip(G, T_c, V_pred):
        mpp = max_power_point(params, float(g), float(tc))
        p_mp = mpp["P_mp"]
        if p_mp <= 0:
            continue
        # Power at predicted voltage.
        i_pred = pv_current_at_voltage(params, float(g), float(tc), float(vp))
        p_pred = float(vp) * i_pred
        effs.append(p_pred / p_mp)
        # Perturbed versions.
        dv = abs(float(vp)) * perturb_frac
        for sign in (+1.0, -1.0):
            v2 = float(vp) + sign * dv
            i2 = pv_current_at_voltage(params, float(g), float(tc), v2)
            p2 = v2 * i2
            (effs_hi if sign > 0 else effs_lo).append(p2 / p_mp)
    return {
        "mean_efficiency": float(np.mean(effs)) if effs else 0.0,
        "min_efficiency": float(np.min(effs)) if effs else 0.0,
        "eff_+1pct": float(np.mean(effs_hi)) if effs_hi else 0.0,
        "eff_-1pct": float(np.mean(effs_lo)) if effs_lo else 0.0,
    }


if __name__ == "__main__":  # pragma: no cover - quick sanity check
    from .dataset import generate_dataset, train_val_test_split
    from .pv_model import select_module, pv_current_at_voltage

    df = generate_dataset(add_noise=False)
    params = select_module()
    X = df[["G", "T_c"]].to_numpy()
    y = df["V_mp"].to_numpy()
    tr, va, te = train_val_test_split(df, test_frac=0.2, val_frac=0.15, seed=42)
    Xtr = tr[["G", "T_c"]].to_numpy(); ytr = tr["V_mp"].to_numpy()
    Xva = va[["G", "T_c"]].to_numpy(); yva = va["V_mp"].to_numpy()
    Xte = te[["G", "T_c"]].to_numpy(); yte = te["V_mp"].to_numpy()

    model = MLPRegressor(ANNConfig(hidden1=16, hidden2=16, max_epochs=300,
                                   patience=30, seed=42))
    model.fit(Xtr, ytr, Xva, yva, verbose=True)
    y_pred = model.predict(Xte)
    print("\nTest metrics:", regression_metrics(yte, y_pred))
    teff = tracking_efficiency(params, Xte[:, 0], Xte[:, 1], y_pred)
    print("Tracking efficiency:", teff)
