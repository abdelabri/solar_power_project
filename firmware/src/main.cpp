/*
 * AI-Enhanced MPPT Controller — firmware main loop (ESP32 / Arduino-ESP32)
 *
 * Control strategy (hybrid):
 *   1. Read sensors: PV voltage, PV current, cell temperature, irradiance.
 *   2. ANN predicts the MPP voltage V_mp from (irradiance, temperature).
 *   3. A short P&O search trims around the predicted V_mp to handle dynamics
 *      and partial shading not captured by the ANN.
 *   4. Convert the voltage error to a PWM duty adjustment for the DC-DC
 *      converter (buck assumed: V_out = D * V_in -> duty set to hold V_pv).
 *   5. Safety: overvoltage / overcurrent / sensor fault force PWM = 0.
 *
 * TensorFlow Lite Micro note:
 *   Instead of the tiny MLP forward pass in mlp_infer.cpp, you may replace
 *   ann_predict_vmp() with a TFLM Interpreter::Invoke() over a quantized
 *   .tflite model (MicroMutableOpResolver with fully_connected + relu only).
 *   The tensor arena needs only a few KB for this 2-16-16-1 network.
 *
 * This is a skeleton: pin numbers, ADC calibration factors, converter gains
 * and safety limits MUST be tuned to the actual hardware before power is
 * applied. Do NOT connect to mains or the grid.
 */

#include <Arduino.h>

#include "mlp_infer.h"

// ===========================================================================
// Hardware configuration (TUNE TO YOUR BOARD)
// ===========================================================================
static constexpr uint32_t PWM_FREQ_HZ = 100'000;   // converter switching freq
static constexpr uint8_t  PWM_CHANNEL = 0;         // LEDC channel
static constexpr uint8_t  PWM_PIN     = 25;        // GPIO -> gate driver

static constexpr uint8_t  PIN_V_PV    = 34;   // PV voltage divider -> ADC1
static constexpr uint8_t  PIN_I_PV    = 35;   // PV current shunt/amp -> ADC1
static constexpr uint8_t  PIN_TEMP    = 32;   // thermistor / temp sensor -> ADC1
static constexpr uint8_t  PIN_IRRAD   = 33;   // irradiance photodiode -> ADC1
static constexpr uint8_t  PIN_FAULT   = 26;   // external fault input (active low)
static constexpr uint8_t  PIN_ESTOP   = 27;   // emergency stop (active low)

// ADC calibration (TUNE: measured with known references)
//   measured_value = adc_counts * counts_to_volts; then apply divider gain.
static constexpr float ADC_COUNTS_TO_VOLTS = 3.3f / 4095.0f;  // ESP32 12-bit, 3.3 V ref

// Voltage divider: V_adc = V_pv * (R2/(R1+R2)).  gain = (R1+R2)/R2.
static constexpr float DIVIDER_GAIN_V = 12.0f;   // e.g. maps 0-40 V -> 0-3.3 V

// Current sense: V_shunt = I * R_shunt; amp gain G.  I = V_adc / (R_shunt*G).
static constexpr float SHUNT_OHMS = 0.010f;      // 10 mOhm
static constexpr float AMP_GAIN   = 50.0f;       // instrumentation amp gain

// Irradiance calibration: G [W/m^2] = adc_volts * IRRAD_W_PER_VOLT.
static constexpr float IRRAD_W_PER_VOLT = 1000.0f / 3.3f;  // placeholder

// Temperature: placeholder linear map; replace with Steinhart-Hart for NTC.
static constexpr float TEMP_DEGC_PER_VOLT = 40.0f / 3.3f;

// ===========================================================================
// Operating limits (SAFETY — TUNE TO YOUR PANEL/CONVERTER)
// ===========================================================================
static constexpr float V_PV_MAX      = 45.0f;    // hard overvoltage limit [V]
static constexpr float I_PV_MAX      = 11.0f;    // overcurrent limit [A]
static constexpr float T_C_MAX       = 85.0f;    // over-temperature limit [C]
static constexpr float G_MIN         = 50.0f;    // below this, MPPT disabled
static constexpr float DUTY_MIN      = 0.05f;
static constexpr float DUTY_MAX      = 0.95f;

// ANN input range (from training data) — clamp out-of-range inputs.
static constexpr float ANN_G_MIN = 50.0f;
static constexpr float ANN_G_MAX = 1100.0f;
static constexpr float ANN_T_MIN = -10.0f;
static constexpr float ANN_T_MAX = 70.0f;

// ===========================================================================
// State
// ===========================================================================
static float duty = 0.10f;          // converter duty cycle (0..1)
static float v_pv_set = 32.0f;      // voltage setpoint [V]
static bool  fault_latched = false; // latched fault -> requires reset
static uint32_t last_loop_ms = 0;
static constexpr uint32_t LOOP_MS = 20;  // 50 Hz control loop

static float po_direction = 1.0f;   // P&O direction: +1 increase V, -1 decrease
static float po_step = 0.2f;        // P&O voltage step [V]
static float prev_v_pv = 0.0f;
static float prev_p_pv = 0.0f;
static bool  po_initialized = false;

// ===========================================================================
// Sensor reading & calibration
// ===========================================================================
static int16_t raw_adc(uint8_t pin) {
    return analogRead(pin);  // 0..4095 on ESP32 (12-bit default)
}

static float read_v_pv() {
    return raw_adc(PIN_V_PV) * ADC_COUNTS_TO_VOLTS * DIVIDER_GAIN_V;
}

static float read_i_pv() {
    float v_adc = raw_adc(PIN_I_PV) * ADC_COUNTS_TO_VOLTS;
    return v_adc / (SHUNT_OHMS * AMP_GAIN);
}

static float read_temp_c() {
    return raw_adc(PIN_TEMP) * ADC_COUNTS_TO_VOLTS * TEMP_DEGC_PER_VOLT;
}

static float read_irradiance() {
    return raw_adc(PIN_IRRAD) * ADC_COUNTS_TO_VOLTS * IRRAD_W_PER_VOLT;
}

// ===========================================================================
// Safety
// ===========================================================================
static bool check_safety(float v_pv, float i_pv, float t_c, bool ext_fault) {
    if (fault_latched) return false;
    if (ext_fault) { fault_latched = true; return false; }
    if (v_pv > V_PV_MAX) { fault_latched = true; return false; }
    if (i_pv > I_PV_MAX) { fault_latched = true; return false; }
    if (t_c > T_C_MAX) { fault_latched = true; return false; }
    if (v_pv < 0.0f || i_pv < 0.0f || t_c < -40.0f) {
        // Sensor nonsense.
        fault_latched = true;
        return false;
    }
    return true;
}

static void set_pwm(float d) {
    if (fault_latched) d = 0.0f;
    if (d < DUTY_MIN) d = 0.0f;       // below minimum -> off
    if (d > DUTY_MAX) d = DUTY_MAX;
    // ESP32 LEDC duty is 0..8191 for 13-bit resolution.
    uint32_t duty_val = (uint32_t)(d * 8191.0f);
    ledcWrite(PWM_CHANNEL, duty_val);
    duty = d;
}

static void fault_shutdown() {
    fault_latched = true;
    set_pwm(0.0f);
    // Optionally drive a hardware shutdown pin to the gate driver here.
}

// ===========================================================================
// Control: ANN feed-forward + P&O trim
// ===========================================================================
static void control_step(float v_pv, float i_pv, float t_c, float irradiance) {
    float p_pv = v_pv * i_pv;

    // Initialize P&O state on first call.
    if (!po_initialized) {
        prev_v_pv = v_pv;
        prev_p_pv = p_pv;
        po_initialized = true;
        v_pv_set = v_pv;
    }

    // 1) ANN feed-forward prediction of V_mp.
    float v_mp_ann = ann_predict_vmp_safe(irradiance, t_c,
                                          ANN_G_MIN, ANN_G_MAX,
                                          ANN_T_MIN, ANN_T_MAX);

    // 2) P&O trim around the ANN prediction.
    float dP = p_pv - prev_p_pv;
    float dV = v_pv - prev_v_pv;
    const float deadband = 0.005f * max(prev_p_pv, 1.0f);  // 0.5% power deadband

    if (irradiance >= G_MIN && fabsf(dP) > deadband) {
        if (dP > 0.0f) {
            // Keep direction.
        } else {
            po_direction = -po_direction;
        }
    }
    // Move toward ANN setpoint with P&O trim.
    float v_po = v_pv + po_direction * po_step;
    // Blend: trust ANN setpoint, but allow P&O to deviate slightly.
    float v_target = 0.7f * v_mp_ann + 0.3f * v_po;
    v_target = constrain(v_target, v_mp_ann - 2.0f, v_mp_ann + 2.0f);

    prev_v_pv = v_pv;
    prev_p_pv = p_pv;
    v_pv_set = v_target;

    // 3) Voltage -> duty. For a buck: V_pv = V_in is set by the converter input
    //    current draw; here we use a simple proportional step on duty.
    float v_err = v_target - v_pv;
    float d_step = 0.002f * v_err;   // gain (TUNE for stability)
    float d_new = duty + d_step;
    set_pwm(d_new);
}

// ===========================================================================
// Arduino setup / loop
// ===========================================================================
void setup() {
    Serial.begin(115200);

    // ADC: 12-bit, attenuate to read up to ~3.3 V (use external divider for >3.3 V).
    analogReadResolution(12);
    analogSetAttenuation(ADC_11db);  // ~0-3.3 V full scale on ESP32

    // PWM / LEDC setup.
    ledcSetup(PWM_CHANNEL, PWM_FREQ_HZ, 13);  // 13-bit resolution
    ledcAttachPin(PWM_PIN, PWM_CHANNEL);
    set_pwm(0.0f);  // start with converter off

    // Fault / E-stop inputs (active low, pullup).
    pinMode(PIN_FAULT, INPUT_PULLUP);
    pinMode(PIN_ESTOP, INPUT_PULLUP);

    // Watchdog: enable ESP32 watchdog (reset if loop stalls).
    // esp_task_wdt_init(5, true);  // uncomment & include esp_task_wdt.h

    last_loop_ms = millis();
    Serial.println("MPPT controller initialized. PWM off.");
}

void loop() {
    uint32_t now = millis();
    if (now - last_loop_ms < LOOP_MS) return;
    last_loop_ms = now;

    // --- Watchdog kick (if enabled) ---
    // esp_task_wdt_reset();

    // --- Read sensors ---
    float v_pv = read_v_pv();
    float i_pv = read_i_pv();
    float t_c  = read_temp_c();
    float g    = read_irradiance();
    bool ext_fault = !digitalRead(PIN_FAULT);   // active low
    bool estop   = !digitalRead(PIN_ESTOP);     // active low

    if (estop) {
        fault_shutdown();
        Serial.println("EMERGENCY STOP");
        return;
    }

    // --- Safety ---
    if (!check_safety(v_pv, i_pv, t_c, ext_fault)) {
        fault_shutdown();
        Serial.println("FAULT: converter disabled");
        return;
    }

    // --- Control ---
    control_step(v_pv, i_pv, t_c, g);

    // --- Telemetry (serial) ---
    Serial.printf("V=%.2f I=%.3f P=%.2f T=%.1f G=%.0f duty=%.3f set=%.2f\n",
                  v_pv, i_pv, v_pv * i_pv, t_c, g, duty, v_pv_set);
}
