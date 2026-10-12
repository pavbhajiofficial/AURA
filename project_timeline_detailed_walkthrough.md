# Your project, explained in complete detail

## The big picture, as an analogy

Think of your whole pipeline as a **factory assembly line for brain signals**.

Raw EEG comes in one end — a messy, noisy, continuous stream of electrical activity, like unsorted mail pouring into a sorting facility. Your job is to build a series of stations that each do one small, well-defined job, so that by the end of the line, a single light turns on: **seizure** or **normal**.

```
Raw EEG  →  [Wavelet station]  →  [Feature station]  →  [Classifier station]  →  Seizure / Normal
              (splits signal        (measures each          (makes the
               into frequency        piece: how long,        final call)
               "bins")                how self-similar,
                                       how energetic)
```

Every phase of your timeline builds, tests, or upgrades one station on this line. Nothing about this is exotic — you're an assembly-line engineer, not an inventor of new physics.

---

## PART 1 — The September sprint (3 weeks, 3 people, Sep 1–23)

### Week 1 (Sep 1–7): Setup & baseline, split three ways

**What's actually happening:** you're proving mail can travel the whole assembly line, even if every station is doing the crudest possible job. This is the single most important week — a bad-but-complete pipeline beats a perfect station sitting alone with no line around it.

**Person A — Data pipeline**

Analogy: A imports the mail and slices envelopes into readable pages. EEG files are hour-long recordings; you can't feed a whole hour into a classifier at once, so you chop it into small windows (e.g. 4 seconds), and stamp each window "seizure" or "normal" using the timestamps CHB-MIT already provides.

```python
import mne

# Load one patient recording
raw = mne.io.read_raw_edf("chb01_03.edf", preload=True)
data = raw.get_data()          # shape: (channels, samples)
sfreq = raw.info['sfreq']      # sampling rate, e.g. 256 Hz

# Slice into 4-second windows
window_size = int(4 * sfreq)
windows = [data[:, i:i+window_size]
           for i in range(0, data.shape[1] - window_size, window_size)]

# Label each window using the known seizure start/end times (from CHB-MIT summary files)
seizure_start, seizure_end = 2996, 3036   # seconds, example from the annotation file
labels = []
for i, w in enumerate(windows):
    t_start = i * 4
    labels.append(1 if seizure_start <= t_start <= seizure_end else 0)
```

**Person B — Baseline classifier**

Analogy: B builds the crudest possible "decision box" — not the real machine yet, just a cardboard placeholder so you can test whether mail flows through the whole line.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# X = feature vectors (from A's pipeline once features exist), y = labels
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

clf = RandomForestClassifier(n_estimators=100)
clf.fit(X_train, y_train)
print("Baseline accuracy:", clf.score(X_test, y_test))
```

If this prints something reasonable (say, 70-80%), your data and labels are probably correct — you've validated the *whole line*, badly, which is exactly the point.

**Person C — Infrastructure & evaluation**

Analogy: C builds the quality-control clipboard that everyone else checks against. Without shared metrics, "it's working" means something different to each of you.

```python
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix

def evaluate(y_true, y_pred):
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Sensitivity (recall):", recall_score(y_true, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
```

Everyone calls this same function from Week 1 onward — one shared scoreboard, not three different ones.

---

### Week 2 (Sep 8–14): Model swap + wavelet swap

**What's happening:** now that the line works end-to-end, you're replacing the cardboard placeholder with something closer to the real machine — but still one station at a time, testing after each swap.

**Feature extraction — the actual DWT + stats**

Analogy: imagine shining white light through a prism. DWT is that prism — it splits your one messy EEG signal into several "colors" (frequency sub-bands). Once split, you measure each color separately.

```python
import pywt
import numpy as np

def extract_features(window):
    # Average across electrode channels to get a single composite signal
    signal = window.mean(axis=0) if window.ndim > 1 else window
    # 4-level DWT produces 5 coefficient sub-bands: [cA4, cD4, cD3, cD2, cD1]
    coeffs = pywt.wavedec(signal, 'db4', level=4)
    features = []
    for band in coeffs:
        line_length = np.sum(np.abs(np.diff(band)))              # how "wiggly" is it
        autocorr = np.correlate(band, band, mode='full')[len(band)-1]  # self-similarity
        autocov = float(np.cov(band))                             # spread around the mean
        periodogram = np.mean(np.abs(np.fft.fft(band))**2)        # energy at frequencies
        features.extend([line_length, autocorr, autocov, periodogram])
    # 5 bands x 4 stats = 20 features (flat), or shape (5, 4) for sequential
    return np.array(features)
```

**Basic RNN, replacing Random Forest**

Analogy: Random Forest looks at a snapshot; an RNN watches a *movie*. EEG is inherently sequential — what happened a second ago matters for what's happening now — so a recurrent network can use that memory. In this design, the 5 wavelet sub-bands are fed as 5 sequential timesteps, each with 4 statistical features.

```python
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SimpleRNN(nn.Module):
    def __init__(self, input_size=4, hidden_size=32):
        super().__init__()
        # input_size=4 stats per sub-band timestep; sequence length is 5
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 2)  # 2 classes: seizure / normal

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])  # use the last timestep's output

model = SimpleRNN(input_size=4, hidden_size=32).to(device)

# Weight classes to handle severe imbalance (seizures are <1% of data)
class_weights = torch.tensor([1.0, 10.0], device=device)
loss_fn = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop pattern:
for epoch in range(20):
    optimizer.zero_grad()
    output = model(X_train_tensor.to(device))
    loss = loss_fn(output, y_train_tensor.to(device))
    loss.backward()
    optimizer.step()
```

This 6-line loop (`zero_grad → forward → loss → backward → step`) is the one pattern every PyTorch project reuses. Memorize its shape, not its details.

**Preictal labeling — the "early warning" layer**

Analogy: instead of only tagging "this is a seizure," you're also tagging "this is the 15 minutes *before* one" — like labeling not just the fire, but the smoke that preceded it.

```python
preictal_window = 15 * 60  # 15 minutes, in seconds
for i, w in enumerate(windows):
    t_start = i * 4
    if seizure_start - preictal_window <= t_start < seizure_start:
        labels[i] = 2  # new class: "preictal"
```

---

### Week 3 (Sep 15–21): Lightweight classifier, GWO tuning, wake-gate

**Swapping in FastRNN/FastGRNN**

Analogy: your basic LSTM is a full-size delivery truck — powerful, but too big and power-hungry for a wearable. FastGRNN is the same idea shrunk into a bicycle courier — smaller, faster to "start moving," far less energy per delivery.

```python
# From Microsoft's EdgeML repo (github.com/microsoft/EdgeML)
from edgeml_pytorch.graph.rnn import FastGRNNCell

# input_size=4 stats per subband, hidden_size=32
cell = FastGRNNCell(input_size=4, hidden_size=32).to(device)
# Same forward/backward training loop pattern as before — this is a near drop-in replacement
```

**GWO tuning**

Analogy: imagine a pack of wolves hunting prey. Each wolf represents one *guess* at good model settings (like hidden size or learning rate). The wolves communicate and gradually converge on the strongest guess — that's literally the algorithm's inspiration, and it's already built for you.

```python
from mealpy import GWO, FloatVar

def fitness_function(solution):
    hidden_size = int(solution[0])
    lr = solution[1]
    # train a small model with these settings, return validation accuracy
    acc = train_and_validate(hidden_size, lr)
    return acc

problem = {
    "obj_func": fitness_function,
    "bounds": FloatVar(lb=[16, 0.0001], ub=[128, 0.01]),
    "minmax": "max",
}
optimizer = GWO.OriginalGWO(epoch=20, pop_size=10)
best = optimizer.solve(problem)
print("Best settings found:", best.solution)
```

You write the "how good is this guess" function; GWO handles the searching.

**Wake-gate**

Analogy: a security guard who only wakes the detective when something looks suspicious, instead of the detective staring at every single frame of every camera all day.

```python
def wake_gate(signal_window, threshold=50.0):
    energy = sum(abs(x) for x in signal_window)
    if energy > threshold:
        return run_full_classifier(signal_window)  # expensive
    else:
        return "normal"  # cheap, no full classifier invoked
```

---

### Final push (Sep 22–23): Results, writeup, buffer

Analogy: this is the dress rehearsal, not opening night. Freeze the code, run your final numbers once, write them down, and don't touch the model again — bugs found on the 23rd don't get fixed, they get footnoted.

---

## PART 2 — The October hardware plan (Oct 1–31)

### The analogy for this whole half

If September was "does the recipe work," October is "does it survive being cooked in a camp stove instead of a professional kitchen." Same recipe, drastically more constrained equipment — and you have to prove it still works, with a stopwatch and a power meter, not just taste-testing.

### Oct 1–5: Quantize & export

Analogy: your trained model speaks in decimals (float32) — like measuring ingredients in fractions of a gram. Your chip only "speaks" in whole numbers efficiently (int8/int16). Quantization is translating your recipe from fractional grams into a whole-number scale that a simple kitchen scale can actually read.

```bash
# Clone EdgeML and use its SeeDot compiler
git clone https://github.com/microsoft/EdgeML.git
cd EdgeML/Tools/SeeDot

# Compile your trained FastGRNN model into fixed-point C code
python SeeDot.py --model /path/to/trained_fastgrnn.pkl --target arduino --wordLength 16
```

```python
# BEFORE flashing anything, validate on your laptop that quantization didn't wreck accuracy
quantized_preds = simulate_fixed_point(model, X_test)
float_preds = model_float32.predict(X_test)
print("Accuracy drop from quantization:", accuracy_score(y_test, float_preds) - accuracy_score(y_test, quantized_preds))
```

### Oct 6–10: Board bring-up (XIAO nRF52840)

Analogy: before you cook the real meal on the camp stove, you boil plain water first — just to confirm the stove lights at all.

```cpp
// Step 1: hello world — confirm the toolchain works before touching ML code
void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(9600);
}
void loop() {
  digitalWrite(LED_BUILTIN, HIGH);
  Serial.println("hello from XIAO");
  delay(500);
  digitalWrite(LED_BUILTIN, LOW);
  delay(500);
}
```

```cpp
// Step 2: load a stored EEG test window and run real inference
#include "model.h"  // your SeeDot-generated C model

// 5 subbands x 4 stats = 20 float features per window
float test_window[20] = { /* precomputed features from one CHB-MIT window */ };

void setup() {
  Serial.begin(9600);
}
void loop() {
  int result = run_inference(test_window);  // from your generated model.h
  Serial.println(result == 1 ? "SEIZURE" : "NORMAL");
  delay(1000);
}
```

### Oct 11–16: Latency & memory

Analogy: a stopwatch on the cook, not the recipe. You're not asking "is the food good" anymore — you're asking "how many seconds does it take to plate it."

```cpp
// Cortex-M4 has a built-in cycle counter — like a stopwatch baked into the chip itself
#include <Arduino.h>

void enableCycleCounter() {
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

void loop() {
  enableCycleCounter();
  uint32_t start = DWT->CYCCNT;

  int result = run_inference(test_window);

  uint32_t end = DWT->CYCCNT;
  uint32_t cycles = end - start;
  float ms = cycles / (float)(SystemCoreClock / 1000);  // convert cycles → milliseconds
  Serial.print("Inference took: "); Serial.print(ms); Serial.println(" ms");
}
```

Memory is even simpler — no code needed, just read your compiler's `.map` file after building, which lists exact Flash and RAM usage, like a receipt showing exactly what was "spent."

### Oct 17–22: Power benchmarking

Analogy: your electricity bill, but for a single delivery instead of a whole month. You're measuring how many milliwatts your "bicycle courier" (FastGRNN) burns per delivery, versus how many the "delivery truck" (a full-size RNN) would have burned.

- Power the XIAO through its battery/JST pins directly (cleaner reading than through USB)
- Use Nordic's **Power Profiler Kit II** with their nRF Connect Power Profiler app
- Measure and log separately:
  - Idle power (wake-gate watching, nothing triggered)
  - Active power (full classifier running)
- The ratio between these two numbers is your wake-gate's actual, provable power savings — the number that goes straight into your results slide

### Oct 23–27: Full-system validation

Analogy: the full dress rehearsal, on the actual camp stove this time, with the whole audience watching. Run your *entire* held-out CHB-MIT test set through the real chip, not just a handful of samples.

```python
# On your laptop: loop through test windows, send each to the board over serial, collect results
import serial
import time
import numpy as np

ser = serial.Serial('/dev/ttyUSB0', 9600)
results = []
for window_features in test_set:
    # Send packed raw float32 bytes over serial
    ser.write(window_features.astype(np.float32).tobytes())
    time.sleep(0.05)
    response = ser.readline().decode().strip()
    results.append(response)

# Compare on-device predictions to your original float32 labels
on_device_accuracy = accuracy_score(y_test, results)
print("Accuracy gap from quantization + real hardware:", float32_accuracy - on_device_accuracy)
```

### Oct 28–31: Patent docs & submission

Analogy: this is the point where you stop cooking and start writing the cookbook — carefully, precisely, and citing every recipe you borrowed from. Your invention disclosure to the TTO should read like a lab report: problem, prior art, exact contribution, and the numbers from Oct 11–27 as your evidence.

---

## One last mental model to keep in your pocket

Every single phase in this entire two-month plan follows the same shape:

```
1. Build the simplest version that could possibly work
2. Prove it runs end-to-end, even badly
3. Swap one piece for the "real" version
4. Re-measure, confirm nothing broke
5. Move to the next piece
```

If you ever feel lost mid-project, ask "which of these 5 steps am I on right now" — it almost always un-sticks you.
