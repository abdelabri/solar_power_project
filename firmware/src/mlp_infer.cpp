#include "mlp_infer.h"

#include <math.h>
#include <stdio.h>

namespace {

float relu(float x) { return x > 0.0f ? x : 0.0f; }

}  // namespace

float ann_predict_vmp(float G, float T_c) {
    /* Normalize inputs using training statistics. */
    float x[ANN_N_IN];
    x[0] = (G - ANN_X_MEAN[0]) / ANN_X_STD[0];
    x[1] = (T_c - ANN_X_MEAN[1]) / ANN_X_STD[1];

    /* Layer 1: n_in -> h1 (ReLU). */
    float a1[ANN_H1];
    for (int j = 0; j < ANN_H1; ++j) {
        float acc = ANN_b1[j];
        for (int i = 0; i < ANN_N_IN; ++i) {
            acc += x[i] * ANN_W1[i * ANN_H1 + j];  // W1 is row-major [n_in][h1]
        }
        a1[j] = relu(acc);
    }

    /* Layer 2: h1 -> h2 (ReLU). */
    float a2[ANN_H2];
    for (int k = 0; k < ANN_H2; ++k) {
        float acc = ANN_b2[k];
        for (int j = 0; j < ANN_H1; ++j) {
            acc += a1[j] * ANN_W2[j * ANN_H2 + k];  // W2 is row-major [h1][h2]
        }
        a2[k] = relu(acc);
    }

    /* Layer 3: h2 -> n_out (linear). */
    float y_norm = ANN_b3[0];
    for (int k = 0; k < ANN_H2; ++k) {
        y_norm += a2[k] * ANN_W3[k * ANN_N_OUT + 0];  // W3 row-major [h2][n_out]
    }

    /* Denormalize output -> V_mp [V]. */
    return y_norm * ANN_Y_STD + ANN_Y_MEAN;
}

float ann_predict_vmp_safe(float G, float T_c,
                           float G_min, float G_max,
                           float T_min, float T_max) {
    /* Range check: clamp inputs to the training range. If inputs are wildly
       out of range, fall back to a nominal guess instead of extrapolating. */
    if (!(G >= G_min && G <= G_max && T_c >= T_min && T_c <= T_max)) {
        /* Out of range: return the nominal V_mp at reference temperature. */
        return ANN_Y_MEAN;
    }
    return ann_predict_vmp(G, T_c);
}
