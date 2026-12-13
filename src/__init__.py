"""AI-Enhanced MPPT Controller - simulation source package.

Modules:
    pv_model.py      - PV single-diode model using pvlib.
    dataset.py       - Synthetic dataset generation (irradiance/temperature/shading).
    mppt_algo.py     - Baseline MPPT: Perturb & Observe and Incremental Conductance.
    ann_model.py     - Pure-NumPy MLP ANN to predict V_mp from G and T_cell.
    utils.py         - Normalization, metrics, and plotting helpers.
    simulate_mppt.py - Integration script comparing P&O, IncCond, and ANN MPPT.
    train_ann.py     - CLI entry point to train and evaluate the ANN.
"""
