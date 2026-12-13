# SESSION_HANDOFF.md
# AI-Enhanced MPPT — Session Handoff

## Project objective
AI-augmented MPPT controller for PV systems: ANN predicts V_mp from irradiance + temperature, with P&O fallback; simulation-first, then embedded MCU deployment.

## Current project status
Simulation phase COMPLETE and verified. All code committed to git (commit b7b2fd3). Hardware/embedded files are skeletons awaiting real module specs and tuning.

## Completed tasks
- PV single-diode model (pvlib CEC module JA Solar 300 W, 60-cell) verified against datasheet STC
- Synthetic dataset generation (G, T_c, shading) with noise + quantization
- P&O and Incremental Conductance MPPT implementations
- NumPy MLP ANN trained: R²=0.87, MAE=0.25 V; tracking eff 99.86%
- Dynamic scenario comparison: ANN 99.63% / 8.01 Wh vs P&O/IncCond ~92.96% / 7.58 Wh
- 23 pytest unit tests all passing
- Firmware skeleton: model_data.h (real weights), mlp_infer forward pass, main.cpp control loop + safety
- README.md, HOWTO_RUN.md, requirements.txt, PROJECT_CONTEXT.md, DEVELOPMENT_LOG.md

## Files modified (this session)
- PROJECT_CONTEXT.md (created) — project context & key decisions
- DEVELOPMENT_LOG.md (created) — development history & bug fixes
- SESSION_HANDOFF.md (created) — this file

## Important implementation details
- TensorFlow NOT installed (382 MB wheel timed out); ANN is pure-NumPy MLP. Firmware mlp_infer.cpp runs without TensorFlow. TFLM .tflite path documented but not executed.
- pvlib API quirks handled: transposed CEC table, calcparams_desoto kwargs, singlediode scalar output, nNsVth=a_ref, G=0 guard
- Default module = JA Solar JAM6(K)(BK)60/300PR (auto-selected from CEC, closest to 300 W). MUST be replaced with user's actual module before hardware.
- Buck topology assumed (panel V_mp ~32 V → 12 V battery/load). Must be confirmed.
- MCU = ESP32 assumed. Must be confirmed.

## Current errors / unresolved problems
- None blocking. Simulation fully green.
- TensorFlow/TFLM conversion not executed on this machine (connection limitation).
- No bench/HIL testing yet — simulation only.

## Last operation performed
Verified `python -m pytest tests/ -q` → 23 passed (70.86s).

## Exact next step to execute
Confirm user-supplied information (module datasheet, target battery voltage, MCU choice, budget, lab equipment) before any hardware design; then optionally run TFLM conversion on a TF-capable machine or proceed to bench testing.

## Important commands / configuration
```
python -m pip install -r requirements.txt
python -m src.compare_all          # regenerate plots
python -m src.train_ann --epochs 800 --out data/ann_model.npz
python -m src.convert_model_to_c.py   # regenerate firmware/include/model_data.h
python -m pytest tests/ -v         # run all 23 tests
```