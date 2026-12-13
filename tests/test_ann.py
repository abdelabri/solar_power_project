"""Unit tests for ann_model.py (NumPy MLP)."""

import numpy as np
import pytest

from src.ann_model import ANNConfig, MLPRegressor, regression_metrics, tracking_efficiency
from src.pv_model import select_module


def test_mlp_predict_shape():
    model = MLPRegressor(ANNConfig(seed=1))
    X = np.random.rand(10, 2)
    # Untrained model should raise.
    with pytest.raises(RuntimeError):
        model.predict(X)


def test_mlp_overfits_tiny_dataset():
    """A small MLP should overfit a tiny deterministic dataset."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(50, 2))
    y = 3.0 * X[:, 0] + 2.0 * X[:, 1] + 0.5  # linear target
    model = MLPRegressor(
        ANNConfig(hidden1=8, hidden2=8, max_epochs=2000, patience=200,
                  learning_rate=1e-2, l2_lambda=0.0, seed=1)
    )
    model.fit(X, y, X, y, verbose=False)
    y_pred = model.predict(X)
    mae = float(np.mean(np.abs(y_pred - y)))
    assert mae < 0.05, mae  # should overfit the tiny dataset


def test_regression_metrics_range():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    m = regression_metrics(y_true, y_pred)
    assert np.isclose(m["MAE"], 0.0)
    assert np.isclose(m["RMSE"], 0.0)
    assert np.isclose(m["R2"], 1.0)

    y_pred2 = np.array([2.0, 2.0, 2.0])
    m2 = regression_metrics(y_true, y_pred2)
    assert 0.0 <= m2["R2"] <= 1.0


def test_save_and_load_roundtrip(tmp_path):
    model = MLPRegressor(ANNConfig(seed=3))
    X = np.random.rand(20, 2)
    y = X[:, 0] + X[:, 1]
    model.fit(X, y, X, y, verbose=False)
    path = tmp_path / "model.npz"
    model.save(str(path))
    model2 = MLPRegressor(ANNConfig(seed=99))
    model2.load(str(path))
    np.testing.assert_allclose(model.predict(X), model2.predict(X))


def test_normalization_saved(tmp_path):
    model = MLPRegressor(ANNConfig(seed=3))
    X = np.random.rand(20, 2) * 1000
    y = X[:, 0] * 0.01 + 30.0
    model.fit(X, y, X, y, verbose=False)
    path = tmp_path / "model.npz"
    model.save(str(path))
    d = np.load(str(path))
    assert "x_mean" in d and "x_std" in d
    assert "y_mean" in d and "y_std" in d
    assert d["x_mean"].shape == (2,)


def test_ann_on_pv_data_runs():
    """End-to-end: train on generated PV dataset and check prediction range."""
    from src.dataset import generate_dataset, train_val_test_split

    df = generate_dataset(add_noise=False)
    tr, va, te = train_val_test_split(df, test_frac=0.2, val_frac=0.15, seed=42)
    Xtr = tr[["G", "T_c"]].to_numpy(); ytr = tr["V_mp"].to_numpy()
    Xva = va[["G", "T_c"]].to_numpy(); yva = va["V_mp"].to_numpy()
    Xte = te[["G", "T_c"]].to_numpy(); yte = te["V_mp"].to_numpy()

    params = select_module()
    model = MLPRegressor(
        ANNConfig(hidden1=16, hidden2=16, max_epochs=300, patience=60,
                  learning_rate=1e-3, seed=42)
    )
    model.fit(Xtr, ytr, Xva, yva, verbose=False)
    y_pred = model.predict(Xte)
    assert y_pred.shape == yte.shape
    # Predictions should lie within a physically sensible V_mp range.
    assert np.all(y_pred > 25.0) and np.all(y_pred < 40.0), y_pred
    m = regression_metrics(yte, y_pred)
    assert m["R2"] > 0.5, m  # should learn the G,Tc -> Vmp relationship
    teff = tracking_efficiency(params, Xte[:, 0], Xte[:, 1], y_pred)
    assert teff["mean_efficiency"] > 0.95, teff


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
