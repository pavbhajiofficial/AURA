# Seizure Detection — Full September Pipeline

## 1. Clone the repo (each teammate)
```bash
git clone <your-repo-url>
cd seizure-detection
```

## 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

## 3. Install Microsoft EdgeML (needed for FastGRNN)
EdgeML isn't a normal pip package — clone it and install locally:
```bash
git clone https://github.com/microsoft/EdgeML.git
cd EdgeML
pip install -e .
cd ..
```

## 4. Download CHB-MIT data (start with patient 1 only)
```bash
mkdir -p data
cd data
wget -r -N -c -np https://physionet.org/files/chbmit/1.0.0/chb01/
cd ..
```

## 5. Folder structure
```
data_pipeline/
  features.py            -> shared DWT feature extraction (flat + sequential)
  windowing.py            -> loads EDF, windows, labels, saves features
  selective_subbands.py   -> optional: energy-based sub-band skipping experiment

classifier/
  baseline.py              -> Random Forest baseline
  rnn_model.py              -> basic PyTorch LSTM
  fastgrnn_model.py         -> lightweight causal FastGRNN (needs EdgeML)

optimization/
  evaluation.py             -> shared accuracy/sensitivity/precision scoring
  gwo_tuning.py             -> deployment-aware GWO (accuracy + memory + latency)
  wake_gate.py              -> cheap always-on threshold gate
  ablation_table.py         -> logs every result to a running CSV

run_pipeline.py             -> runs stages 1-3 end to end automatically
```

## 6. Run it, in this order
```bash
# Step 1: build features from real EEG data (edit the file paths inside first)
python data_pipeline/windowing.py

# Step 2: run baseline -> RNN -> FastGRNN automatically, logging each to the ablation table
python run_pipeline.py

# Step 3 (slower, run separately once FastGRNN looks reasonable): deployment-aware tuning
python optimization/gwo_tuning.py

# Check your running results table any time
python optimization/ablation_table.py
```

## 7. What "Week 1 done" looks like
`run_pipeline.py` finishes without errors and prints a nonzero sensitivity
for at least the Random Forest baseline. That's proof your features carry
real signal — the actual finish line, not perfect accuracy.

## 8. Git workflow — commit after every stage, not just at week's end
```bash
git add .
git commit -m "Stage 1: baseline pipeline working"
git push
```

## Notes for whoever gets stuck
- `windowing.py`'s summary-file parser assumes CHB-MIT's standard text
  format. If a specific file's timestamps don't parse, that's a known
  quirk, not a sign of a deeper bug — check that file's summary text by eye.
- `dwt_features_sequential` treats each of the 5 wavelet sub-bands as one
  timestep — that's why `X_seq.npy` has shape `(n_windows, 5, 4)`.
- If `fastgrnn_model.py` fails to import `edgeml_pytorch`, the EdgeML
  install in step 3 didn't complete — re-check that `pip install -e .`
  ran inside the cloned EdgeML folder without errors.
- Paste any exact error message into the team chat (or to Claude) before
  spending more than 15 minutes stuck on it alone.
