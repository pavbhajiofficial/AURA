"""
optimization/test_motion_gating.py
Empirical evaluation of Bounded, Artifact-Gated Online Normalizer vs Unbounded Normalizer
on wearable SeizeIT2 recording (sub-002 run-01).
"""
import os
import sys
for p in ["classifier", "data_pipeline", "optimization"]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from simple_edf import SimpleEDFReader
from seizeit2_loader import parse_bids_events, window_seizeit2_recording
from features import dwt_features_sequential, apply_normalizer, fit_normalizer
from eval_utils import compute_alarms, evaluate_events
from fastgrnn_model import FastGRNNClassifier, train_fastgrnn


class BoundedOnlineNormalizer:
    def __init__(self, mean0, std0, alpha=0.005, warm=60):
        self.m0 = np.array(mean0, dtype=np.float32).copy()
        self.std0 = np.array(std0, dtype=np.float32).copy()
        self.v0 = self.std0 ** 2
        self.m = self.m0.copy()
        self.v = self.v0.copy()
        self.a = float(alpha)
        self.warm = int(warm)
        self.n = 0
        self.f = None

    def __call__(self, raw):
        self.f = np.log10(np.clip(raw, 1e-8, None)).astype(np.float32)
        std_safe = np.sqrt(np.maximum(self.v, 1e-8))
        return np.clip((self.f - self.m) / std_safe, -10.0, 10.0).astype(np.float32)

    def update(self, is_normal=True, is_artifact=False):
        if self.f is None or is_artifact or not is_normal:
            self.n += 1
            return
        
        # Bounded adaptation
        new_m = (1.0 - self.a) * self.m + self.a * self.f
        self.m = np.clip(new_m, self.m0 - 1.5 * self.std0, self.m0 + 1.5 * self.std0)

        new_v = (1.0 - self.a) * self.v + self.a * (self.f - self.m) ** 2
        self.v = np.clip(new_v, 0.25 * self.v0, 2.25 * self.v0)
        self.n += 1


def main():
    eeg_edf = "data/seizeit2/sub-002/ses-01/eeg/sub-002_ses-01_task-szMonitoring_run-01_eeg.edf"
    events_tsv = "data/seizeit2/sub-002/ses-01/eeg/sub-002_ses-01_task-szMonitoring_run-01_events.tsv"
    mov_edf = "data/seizeit2/sub-002/ses-01/mov/sub-002_ses-01_task-szMonitoring_run-01_mov.edf"

    intervals, _ = parse_bids_events(events_tsv, return_masked=True)
    r = SimpleEDFReader(eeg_edf)
    eeg_signals, chs, fs = r.read_channels(['BTEleft SD', 'CROSStop SD'])

    windows_ch0, labels_ch0, w_times = window_seizeit2_recording(
        eeg_signals[:1], fs, intervals, window_sec=4.0, stride_sec=1.0
    )
    raw_feats = np.array([dwt_features_sequential(w[0]) for w in windows_ch0])
    labels = np.array(labels_ch0)
    w_count = len(labels)
    total_sec = w_count * 1.0

    # Accelerometer motion
    r_mov = SimpleEDFReader(mov_edf)
    mov_signals, _, fs_mov = r_mov.read_channels(['EEG SD ACC X', 'EEG SD ACC Y', 'EEG SD ACC Z'])
    mag = np.sqrt(mov_signals[0]**2 + mov_signals[1]**2 + mov_signals[2]**2)
    w_samp = int(4.0 * fs_mov)
    s_samp = int(1.0 * fs_mov)
    motion_flags = np.zeros(w_count, dtype=bool)
    for i in range(min((len(mag) - w_samp) // s_samp + 1, w_count)):
        w = mag[i*s_samp : i*s_samp + w_samp]
        if np.std(w) >= 0.005: # Gross movement threshold
            motion_flags[i] = True

    print(f"Loaded {w_count} windows ({total_sec/3600:.2f}h), {len(intervals)} clinical seizures.")
    print(f"Gross motion active in {int(motion_flags.sum())} windows ({motion_flags.mean()*100:.1f}%)")

    # Baseline prior
    clean_init = raw_feats[:500][~motion_flags[:500]]
    mean0, std0 = fit_normalizer(clean_init if len(clean_init) > 50 else raw_feats[:200])

    # Pre-trained model
    X_train = np.load("data_pipeline/features_out/X_seq.npy")
    y_train = np.load("data_pipeline/features_out/y.npy")
    model, _, _ = train_fastgrnn(X_train, y_train, hidden_size=48, epochs=15, verbose=False)
    model.eval()

    # 1. Config A: Frozen Normalization
    X_frozen = apply_normalizer(raw_feats, mean0, std0)
    with torch.no_grad():
        probs_frozen = torch.softmax(model(torch.tensor(X_frozen, dtype=torch.float32)), dim=-1)[:, 1].numpy()
    preds_frozen = (probs_frozen >= 0.60).astype(int)
    alarms_frozen, _ = compute_alarms(preds_frozen, w_times, raise_persist_sec=5.0, clear_persist_sec=20.0, refractory_sec=60.0)
    ev_frozen = evaluate_events(alarms_frozen, intervals, total_duration_sec=total_sec, preictal_tolerance_sec=0.0)

    # 2. Config B: Unbounded Self-Calibrating Normalizer (The problematic one from AURA_8/9)
    from features import OnlineNormalizer
    norm_unbounded = OnlineNormalizer(mean0, std0, alpha=0.005, warm=30)
    preds_unbounded = np.zeros(w_count, dtype=int)
    for i in range(w_count):
        w_norm = norm_unbounded(raw_feats[i])
        with torch.no_grad():
            p = torch.softmax(model(torch.tensor(w_norm[np.newaxis, ...], dtype=torch.float32)), dim=-1)[0, 1].item()
        pr = int(p >= 0.60)
        preds_unbounded[i] = pr
        norm_unbounded.update(is_normal=(pr == 0))
    alarms_unbounded, _ = compute_alarms(preds_unbounded, w_times, raise_persist_sec=5.0, clear_persist_sec=20.0, refractory_sec=60.0)
    ev_unbounded = evaluate_events(alarms_unbounded, intervals, total_duration_sec=total_sec, preictal_tolerance_sec=0.0)

    # 3. Config C: Bounded, Motion-Gated Normalizer (Proposed Solution)
    norm_bounded = BoundedOnlineNormalizer(mean0, std0, alpha=0.005, warm=30)
    preds_bounded = np.zeros(w_count, dtype=int)
    for i in range(w_count):
        w_norm = norm_bounded(raw_feats[i])
        with torch.no_grad():
            p = torch.softmax(model(torch.tensor(w_norm[np.newaxis, ...], dtype=torch.float32)), dim=-1)[0, 1].item()
        pr = int(p >= 0.60)
        preds_bounded[i] = pr
        # Freeze adaptation during gross motion or suspected high probability
        is_art = motion_flags[i] or (p >= 0.20)
        norm_bounded.update(is_normal=(pr == 0), is_artifact=is_art)
    alarms_bounded, _ = compute_alarms(preds_bounded, w_times, raise_persist_sec=5.0, clear_persist_sec=20.0, refractory_sec=60.0)
    ev_bounded = evaluate_events(alarms_bounded, intervals, total_duration_sec=total_sec, preictal_tolerance_sec=0.0)

    print("\n" + "=" * 85)
    print("  STRICT CAUSAL EVALUATION (Tolerance = 0.0s strict, sub-002 run-01)")
    print("=" * 85)
    print(f"M0: Baseline Frozen Norm         | Sens: {ev_frozen['sensitivity']*100:5.1f}% ({ev_frozen['seizures_caught']}/2) | FA/hr: {ev_frozen['fa_per_hour']:5.2f} | Delay: {ev_frozen['delays']}")
    print(f"M1: Unbounded Normalizer (Old)   | Sens: {ev_unbounded['sensitivity']*100:5.1f}% ({ev_unbounded['seizures_caught']}/2) | FA/hr: {ev_unbounded['fa_per_hour']:5.2f} | Delay: {ev_unbounded['delays']}")
    print(f"M1: Bounded Motion-Gated (New)   | Sens: {ev_bounded['sensitivity']*100:5.1f}% ({ev_bounded['seizures_caught']}/2) | FA/hr: {ev_bounded['fa_per_hour']:5.2f} | Delay: {ev_bounded['delays']}")
    print("=" * 85)

if __name__ == "__main__":
    main()
