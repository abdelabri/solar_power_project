#ifndef MLP_INFER_H
#define MLP_INFER_H

#include <stddef.h>
#include <stdint.h>

#include "model_data.h"

/*
 * Tiny MLP inference for the MPPT voltage predictor.
 *
 * This is a plain-C++ forward pass of the same architecture trained by
 * src/ann_model.py (2 inputs -> H1 ReLU -> H2 ReLU -> 1 linear output). It runs
 * on any MCU (ESP32 / STM32) WITHOUT TensorFlow Lite Micro.
 *
 * If you prefer the official TFLM path, generate a .tflite flatbuffer on a
 * TensorFlow-capable machine (full-integer quantization, MicroMutableOpResolver
 * with only fully_connected + relu), xxd it to a C array, and replace the
 * ann_predict() body below with interpreter->Invoke(). The tensor arena only
 * needs a few KB for this tiny model.
 *
 * Normalization (must match training):
 *   x_norm[i] = (x[i] - ANN_X_MEAN[i]) / ANN_X_STD[i]
 *   y = y_norm * ANN_Y_STD + ANN_Y_MEAN   (y_norm is the network output)
 */

/* Predict V_mp [V] from irradiance G [W/m^2] and cell temperature T_c [deg C]. */
float ann_predict_vmp(float G, float T_c);

/* Clamp inputs to the training range and predict; returns NaN if model data
   is missing (guard against a failed flash load). */
float ann_predict_vmp_safe(float G, float T_c,
                           float G_min, float G_max,
                           float T_min, float T_max);

#endif /* MLP_INFER_H */
