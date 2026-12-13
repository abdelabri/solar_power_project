# DEVELOPMENT_LOG.md
# AI-Enhanced MPPT — Development Log

## Session 1 (2026-12-13) — Initial implementation complete

### Environment
- Windows 11, PowerShell, Python 3.14.2, pip 26.2.1, git 2.53.0
- Installed: pvlib==0.16.1, numpy, scipy, pandas, matplotlib, pytest, h5py
- TensorFlow NOT installed (382 MB wheel timed out; pure-NumPy MLP used instead)

### Completed
- Initialized git repo, created directory structure (src, tests, plots, notebooks, reports, data, firmware)
- src/pv_model.py: single-diode model via pvlib CEC; DeSoto adjustment; implicit IV solve via Brent; MPP extraction. Fixed pvlib API issues:
  * CEC retrieve_sam() is transposed (index=params, columns=modules)
  * calcparams_desoto() kwargs: effective_irradiance (W/m^2), R_s (not R_s_ref)
  * singlediode() has no ivcurve_pnts kwarg; returns scalars (i_sc, v_oc, i_mp, v_mp, p_mp)
  * nNsVth = a_ref (verified against STC datasheet), NOT a_ref*Ns*Vth
  * pvlib divides by zero at G=0 → added guard returning zero curve
- src/dataset.py: synthetic (G, T_c, shade_fraction) → MPP dataset; noise; ADC quantization; dynamic scenario generator; train/val/test split
- src/mppt_algo.py: P&O and Incremental Conductance; step-size, deadband, low-irradiance disable; fixed stale `direction` bug in IncCond
- src/ann_model.py: NumPy MLP (2→16→16→1), Adam + early stopping, normalization, metrics (MAE/RMSE/R²), tracking efficiency; fixed Adam in-place update bug (params[key][...] = ...)
- src/train_ann.py, simulate_mppt.py, compare_all.py, convert_model_to_c.py
- firmware/: model_data.h (real weights), mlp_infer.h/.cpp (ANN forward pass), main.cpp (control loop, PWM, watchdog, safety)
- tests/: test_pv_model.py, test_mppt.py, test_ann.py — 23 tests
- README.md, HOWTO_RUN.md, requirements.txt, .gitignore

### Bugs fixed
1. pvlib calcparams_desoto keyword `R_s_ref` → `R_s`
2. pvlib nNsVth: a_ref already = nNsVth in Volts (do not multiply by Ns*Vth again)
3. pvlib G=0 division by zero → guard returning zero curve
4. Adam update rebound dict instead of in-place → params[key][...] = ...
5. IncCond `info["direction"]` captured stale value → compute direction before building info dict
6. P&O same stale-direction pattern → set info["direction"] before return
7. compare_all.py referenced scenario["P_mp_true"] → changed to scenario["P_mp"]

### Results
- ANN test: R²=0.87, MAE=0.25 V, RMSE=0.36 V; tracking eff 99.86% mean / 99.09% min
- Dynamic scenario: ANN 99.63% eff / 8.01 Wh vs P&O/IncCond ~92.96% / 7.58 Wh
- plots/: iv_curves.png, mppt_comparison.png, efficiency_bar.png
- git commit b7b2fd3 (22 files, 3227 insertions)

### Remaining / next
- Confirm user-supplied info (module datasheet, battery voltage, MCU, budget, lab equipment)
- Replace default module with real module before hardware design
- Optional: TensorFlow/TFLM .tflite conversion on a TF-capable machine
- HIL/CIL bench testing (not yet done — simulation only)

### Last operation
Verified `python -m pytest tests/ -q` → 23 passed.