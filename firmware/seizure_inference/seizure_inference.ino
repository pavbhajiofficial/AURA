/*
  seizure_inference.ino

  Loads your converted model, runs inference on a stored test window, and
  measures inference latency using the Cortex-M4's built-in cycle counter.

  Before running:
  1. Install Arduino_TensorFlowLite manually (see README -- it's no longer
     in Library Manager as of early 2025).
  2. Generate model_data.h from your .tflite file (xxd -i, see README).
  3. Replace test_window[] below with real feature values from one of
     your saved CHB-MIT test windows.
*/

#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"  // your converted model, from xxd -i

// Cortex-M4 built-in cycle counter -- a stopwatch baked into the chip
#define DWT_CTRL   (*(volatile uint32_t*)0xE0001000)
#define DWT_CYCCNT (*(volatile uint32_t*)0xE0001004)
#define DEMCR      (*(volatile uint32_t*)0xE000EDFC)

namespace {
  tflite::ErrorReporter* error_reporter = nullptr;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;

  // Start small; if AllocateTensors() fails below, increase this.
  constexpr int kTensorArenaSize = 8 * 1024;
  uint8_t tensor_arena[kTensorArenaSize];
}

void enableCycleCounter() {
  DEMCR |= (1 << 24);   // enable trace
  DWT_CYCCNT = 0;
  DWT_CTRL |= 1;        // enable the cycle counter
}

void setup() {
  Serial.begin(9600);
  while (!Serial) { }

  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    error_reporter->Report(
        "Model schema mismatch! Model is version %d, library expects %d.",
        model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  static tflite::AllOpsResolver resolver;

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    error_reporter->Report(
        "AllocateTensors() failed -- try increasing kTensorArenaSize");
    return;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  enableCycleCounter();
  Serial.println("Model loaded. Ready for inference.");
}

// Replace with real values from one saved test window: shape (5, 4)
// flattened to 20 floats, matching dwt_features_sequential's output.
float test_window[20] = {
  0, 0, 0, 0,
  0, 0, 0, 0,
  0, 0, 0, 0,
  0, 0, 0, 0,
  0, 0, 0, 0
};

void loop() {
  for (int i = 0; i < 20; i++) {
    input->data.f[i] = test_window[i];
  }

  uint32_t start_cycles = DWT_CYCCNT;
  TfLiteStatus invoke_status = interpreter->Invoke();
  uint32_t end_cycles = DWT_CYCCNT;

  if (invoke_status != kTfLiteOk) {
    Serial.println("Invoke failed");
    delay(1000);
    return;
  }

  float score_normal = output->data.f[0];
  float score_seizure = output->data.f[1];
  int predicted = (score_seizure > score_normal) ? 1 : 0;

  float ms = (end_cycles - start_cycles) / (float)(SystemCoreClock / 1000);

  Serial.print("Prediction: ");
  Serial.print(predicted == 1 ? "SEIZURE" : "NORMAL");
  Serial.print(" | Inference time: ");
  Serial.print(ms);
  Serial.println(" ms");

  delay(1000);
}
