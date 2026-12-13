# AI-Enhanced MPPT Controller for Photovoltaic Systems

Simulation-first design and implementation of an AI-assisted Maximum Power Point
Tracking (MPPT) system for a PV array, from the single-diode PV model through
baseline algorithms, an ANN MPP predictor, and an embedded MCU firmware skeleton.

> **Status:** Simulation phase complete and verified (23 unit tests pass).
> Hardware/embedded files are skeletons to be tuned to real hardware before any
> power is applied. **Do not connect to mains or the grid.**

## Repository layout

```
solar_power_project/
├── README.md               # this file
├── HOWTO_RUN.md            # exact commands to reproduce results
├── requirements.txt        # Python dependencies
├── src/                    # simulation source
│   ├── __init__.py
│   ├── pv_model.py         # PV single-diode model (pvlib)
│   ├── dataset.py          # synthetic (G, Tc, shading) -> MPP dataset
│   ├── mppt_algo.py        # P&O and Incremental Conductance MPPT
│   ├── ann_model.py        # pure-NumPy MLP (train/eval), metrics
│   ├── train_ann.py        # CLI: train & save the ANN
│   ├── simulate_mppt.py    # P&O / IncCond / ANN simulation
│   ├── compare_all.py      # comparison + plots
│   └── convert_model_to_c.py   # trained weights -> C arrays for MCU
├── tests/                  # pytest unit tests (23 tests)
│   ├── test_pv_model.py
│   ├── test_mppt.py
│   └── test_ann.py
├── firmware/               # embedded MCU skeleton (ESP32 / Arduino)
│   ├── include/
│   │   ├── model_data.h    # REAL trained weights (auto-generated)
│   │   └── mlp_infer.h
│   └── src/
│       ├── mlp_infer.cpp   # MLP forward pass (no TensorFlow needed)
│       └── main.cpp        # control loop, PWM, watchdog, safety
├── data/                   # generated datasets + trained model (.npz, gitignored)
├── plots/                  # generated figures (gitignored)
├── notebooks/              # optional exploratory analysis
├── reports/                # optional generated reports
└── .gitignore
```

## Key results (from running the code)

| Method | Mean efficiency | Energy (120 s scenario) |
|--------|----------------|-------------------------|
| P&O    | 92.96%         | 7.58 Wh                 |
| IncCond| 92.98%         | 7.58 Wh                 |
| ANN    | 99.63%         | 8.01 Wh                 |

* ANN test-set: MAE = 0.25 V, RMSE = 0.36 V, R² = 0.87 on predicting V_mp.
* ANN tracking efficiency: mean 99.86%, min 99.09% (power at predicted V_mp /
  true P_mp).
* PV model reproduces the datasheet STC point (JA Solar 300 W, 60-cell mono:
  V_mp 32.26 V, I_mp 9.3 A, P_mp 300 W, V_oc 39.85 V, I_sc 9.75 A).

## Default assumptions (must be confirmed before hardware)

Because the user-supplied information checklist (PV module datasheet, target
battery voltage, MCU choice, budget, lab equipment) was not provided, the
following realistic assumptions are used and **must be replaced**:

* **PV module:** JA Solar JAM6(K)(BK)60/300PR (300 W, 60-cell mono-Si),
  auto-selected from pvlib's CEC database (closest to 300 W).
* **Target:** 12 V battery/load → a **buck** converter (panel V_mp ~32 V >
  battery 12 V).
* **MCU:** ESP32 (TFLM Tier-1 supported, Wi-Fi for logging, ample RAM).
* **ANN inputs:** irradiance + cell temperature → V_mp. (Voltage is predicted,
  not duty cycle, so the topology doesn't need to be baked into the model.)

## Quick start

```bash
# 1. Install Python dependencies
python -m pip install -r requirements.txt

# 2. Run the full simulation & comparison (generates plots/)
python -m src.compare_all

# 3. Train & save the ANN (writes data/ann_model.npz)
python -m src.train_ann --epochs 800 --out data/ann_model.npz

# 4. Run unit tests
python -m pytest tests/ -v

# 5. Convert trained weights to C arrays for the MCU
python src/convert_model_to_c.py   # writes firmware/include/model_data.h
```

See `HOWTO_RUN.md` for the detailed phased workflow (PV simulation → data
generation → baseline MPPT → ANN training → integration → embedded porting).

## Methodology notes

* **Simulation first:** everything is developed and validated in Python before
  any hardware. pvlib implements the single-diode / DeSoto model.
* **No data leakage:** train/validation/test are split by scenario; the ANN only
  sees current irradiance/temperature (no future information).
* **Hybrid control:** the ANN gives a feed-forward V_mp setpoint; a short P&O
  trim fine-tunes around it and provides a safe fallback under partial shading or
  unmodeled dynamics.
* **ANN not claimed novel:** many AI-MPPT methods exist; the contribution is the
  integrated comparative evaluation under realistic, dynamic conditions.
* **Safety:** the firmware skeleton includes overvoltage/overcurrent/
  over-temperature shutoff, a watchdog, and an emergency-stop input. No grid
   connection is included or supported.

## Embedded deployment (firmware/)

The MCU firmware skeleton (ESP32/Arduino) reads four sensors (PV voltage,
current, temperature, irradiance), runs the ANN MLP forward pass (`mlp_infer.cpp`
— no TensorFlow required on-device), blends it with a P&O trim, and updates the
PWM duty with safety cutoffs.

* `firmware/include/model_data.h` holds the **real trained weights** exported
  from `data/ann_model.npz` via `src/convert_model_to_c.py`.
* To use TensorFlow Lite Micro instead: retrain an equivalent Keras model,
  convert to a quantized `.tflite`, `xxd` it to a C array, and replace
  `ann_predict_vmp()` with `interpreter->Invoke()` (MicroMutableOpResolver with
  `fully_connected` + `relu`). The tensor arena needs only a few KB for this
  2-16-16-1 network.

## Disclaimer

All component values, pin assignments, and ratings in `firmware/` and this
document are illustrative placeholders. Final numeric sizing (inductor,
capacitor, MOSFET, fuses, sensors) requires the actual module datasheet and
load/battery specification. No results or specifications are fabricated; every
figure and number is generated by the code in `src/`.
