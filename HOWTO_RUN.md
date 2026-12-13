# HOWTO_RUN — Reproducing the AI-Enhanced MPPT results

Exact commands for each phase of the project. Run from the repository root:

```
C:\Users\computer\Desktop\solar_power_project>
```

## 0. Environment

```bash
python --version          # Python 3.10+ (tested on 3.14.2)
python -m pip install -r requirements.txt
```

`requirements.txt` pins: numpy, scipy, pandas, matplotlib, pvlib==0.16.1,
h5py, pytest. TensorFlow is intentionally not required (the ANN is a pure-NumPy
MLP); it is only needed if you want to produce a `.tflite` for TFLM, which can
be done on a separate TensorFlow-capable machine.

## Phase 1 — PV single-diode model

```bash
# Sanity check: load a CEC module and print its STC MPP
python -c "
from src.pv_model import select_module, max_power_point
p = select_module()
m = max_power_point(p, G=1000.0, T_c=25.0)
print(m)
"
# Expected: V_mp~32.26 V, I_mp~9.30 A, P_mp~300 W, V_oc~39.85 V, I_sc~9.75 A
```

## Phase 2 — Dataset generation

```bash
python -m src.dataset
# Generates (G, T_c, shade) -> MPP dataset; prints shape and ranges
# Output is NOT saved by default; add save/load via src.dataset.save_dataset
```

## Phase 3 — Baseline MPPT (P&O and IncCond)

```bash
python -m src.simulate_mppt
# Runs P&O and IncCond over a dynamic irradiance scenario; prints efficiencies
```

## Phase 4 — ANN training

```bash
python -m src.train_ann --epochs 800 --out data/ann_model.npz
# Trains the NumPy MLP; prints train/val loss; saves model + normalization stats
```

## Phase 5 — Full comparison + plots

```bash
python -m src.compare_all
# Runs P&O / IncCond / ANN on the same scenario; saves plots/*.png
```

## Phase 6 — Unit tests

```bash
python -m pytest tests/ -v
# 23 tests should pass
```

## Embedded (MCU) — convert weights to C arrays

```bash
python src/convert_model_to_c.py
# Writes firmware/include/model_data.h with the real trained weights
```

Then copy `firmware/` into your ESP32 (Arduino) or STM32 project, tune the pin
assignments, ADC calibration, and safety limits in `firmware/src/main.cpp`, and
build with your toolchain (Arduino-ESP32, PlatformIO, or STM32CubeIDE).

## Expected outputs

- `data/ann_model.npz` — trained ANN weights + normalization stats
- `plots/iv_curves.png`, `plots/mppt_comparison.png`, `plots/efficiency_bar.png`
- `firmware/include/model_data.h` — MCU-ready C arrays
- Test report: 23 passing tests

## Notes

- The default module is auto-selected from pvlib's CEC database. Replace with
  your actual module datasheet values before hardware design.
- No results are fabricated; every figure/number is produced by running the code.
- No grid/mains connection is included or supported.
