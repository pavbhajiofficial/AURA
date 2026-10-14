"""
run_ablation_matrix.py

Executes the definitive 2x2 Ablation Experiment proving the thesis:
"A single-chip behind-the-ear detector that self-calibrates to the wearer (Mechanism 1)
and spends energy only when needed via streaming early exit (Mechanism 2)."

The 2x2 Matrix:
  1. [Baseline]           : Frozen Normalizer        x  No Early Exit (Full Pass)
  2. [Mechanism 1 Only]   : Self-Calibrating Online  x  No Early Exit (Full Pass)
  3. [Mechanism 2 Only]   : Frozen Normalizer        x  Streaming Early Exit
  4. [Proposed Synthesis] : Self-Calibrating Online  x  Streaming Early Exit

Metrics reported per configuration:
  - Sensitivity (% seizures caught)
  - False Alarm Rate (False Alarms / Hour)
  - Onset-to-Detection Delay (seconds)
  - Average Compute / Energy Savings (% wavelet operations saved)
  - Robustness under electrode contact gain shifts (x0.5, x1.0, x2.0, x3.0)
"""

import sys
sys.path.append("data_pipeline")
sys.path.append("classifier")
sys.path.append("optimization")

import os
import numpy as np
import torch
from windowing import build_dataset, parse_summary_file
from features import dwt_features_sequential, apply_normalizer, OnlineNormalizer
from fastgrnn_model import train_fastgrnn, FastGRNNClassifier
from onset_latency import compute_onset_latency, summarize_latencies
from temporal_smoothing import apply_hysteresis, false_alarm_rate
from ablation_table import log_result

WINDOW_SEC = 4
DATA_DIR = "data/chb01"
SUMMARY = f"{DATA_DIR}/chb01-summary.txt"
TEST_FILES = ["chb01_04.edf"]


def evaluate_stream(model, X_seq_raw, y, intervals, use_online_norm, use_early_exit,
                    mean0, std0, exit_threshold=0.90, gain=1.0, alpha=0.02, warm=60):
    # Apply synthetic electrode gain shift if testing contact variance
    scaled_raw = X_seq_raw * (gain ** 2)  # energy/variance scales as gain^2

    # Step 1: Normalization
    if use_online_norm:
        normalizer = OnlineNormalizer(mean0, std0, alpha=alpha, warm=warm)
        # Process causally
        X_norm = np.zeros_like(scaled_raw, dtype=np.float32)
        for i in range(len(scaled_raw)):
            X_norm[i] = normalizer(scaled_raw[i])
            # Device updates on warm-up or when previous window was normal
            normalizer.update(True)
    else:
        # Frozen normalizer
        X_norm = apply_normalizer(scaled_raw, mean0, std0)

    # Step 2: Inference
    if use_early_exit:
        preds, exit_steps, costs = model.predict_early_exit(X_norm, exit_threshold=exit_threshold)
        mean_cost = costs.mean()
        mean_savings_pct = (1.0 - mean_cost) * 100.0
        avg_exit_step = exit_steps.mean()
    else:
        device = next(model.parameters()).device
        with torch.no_grad():
            preds = model(torch.tensor(X_norm, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()
        exit_steps = np.full(len(preds), 4)
        mean_savings_pct = 0.0
        avg_exit_step = 4.0

    # Step 3: Metrics
    # Clinical Sensitivity
    seizure_mask = (y == 1)
    n_seizures = seizure_mask.sum()
    if n_seizures > 0:
        sensitivity = (preds[seizure_mask] == 1).sum() / n_seizures
    else:
        sensitivity = 1.0

    # Temporal hysteresis
    smoothed_preds = apply_hysteresis(preds, consecutive_required=2)

    # False Alarms per hour
    total_hours = (len(y) * WINDOW_SEC) / 3600.0
    normal_mask = (y == 0)
    # Count transitions 0 -> 1 in smoothed preds during normal time
    transitions = np.diff(np.concatenate([[0], smoothed_preds])) == 1
    false_alarms = (transitions & normal_mask).sum()
    fa_per_hour = false_alarms / max(0.01, total_hours)

    # Onset detection delay
    latencies = compute_onset_latency(smoothed_preds, WINDOW_SEC, intervals)
    lat_summary = summarize_latencies(latencies)
    median_delay = lat_summary["median_latency"] if lat_summary["median_latency"] is not None else -1.0

    accuracy = (preds == y).mean()

    return {
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "fa_per_hour": fa_per_hour,
        "false_alarm_windows": (preds[normal_mask] == 1).sum(),
        "median_delay": median_delay,
        "energy_savings_pct": mean_savings_pct,
        "avg_exit_step": avg_exit_step,
        "raw_preds": preds,
        "smoothed_preds": smoothed_preds
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "="*80)
    print("  AURA 2x2 MECHANISM ABLATION STUDY & CONTACT ROBUSTNESS")
    print("="*80)

    # Load training features and baseline norm priors
    X_train = np.load("data_pipeline/features_out/X_seq.npy")
    y_train = np.load("data_pipeline/features_out/y.npy")
    norm_stats = np.load("data_pipeline/features_out/norm_stats.npz")
    mean0, std0 = norm_stats["mean"], norm_stats["std"]

    # Train multi-head FastGRNN model
    print(f"\nTraining Multi-Head FastGRNN on device: {device}...")
    model, _, _ = train_fastgrnn(X_train, y_train, epochs=200, device=device)

    # Load held-out test recording (chb01_04.edf)
    test_path = os.path.join(DATA_DIR, TEST_FILES[0])
    if not os.path.exists(test_path):
        print(f"Error: {test_path} not found.")
        return

    print(f"\nExtracting raw streaming features for held-out file: {TEST_FILES[0]}...")
    X_test_raw, y_test = build_dataset(test_path, SUMMARY, window_sec=WINDOW_SEC,
                                       feature_fn=dwt_features_sequential)
    intervals = parse_summary_file(SUMMARY, TEST_FILES[0])
    print(f"Loaded {len(y_test)} windows ({int(y_test.sum())} seizure windows, seizures at {intervals})")

    # The 2x2 Matrix Configurations
    configs = [
        ("M0: Frozen Norm + No Early Exit (Baseline)", False, False),
        ("M1: Self-Calibrating Norm + No Early Exit", True, False),
        ("M2: Frozen Norm + Streaming Early Exit", False, True),
        ("M1+M2: Self-Calibrating + Early Exit (Proposed)", True, True),
    ]

    results = []
    print("\n" + "-"*80)
    print(f"{'Configuration':<45} | {'Sens':<6} | {'FA/hr':<6} | {'Delay(s)':<8} | {'Energy Saved':<12}")
    print("-"*80)

    for name, use_online, use_ee in configs:
        m = evaluate_stream(model, X_test_raw, y_test, intervals,
                            use_online_norm=use_online, use_early_exit=use_ee,
                            mean0=mean0, std0=std0)
        results.append((name, m))
        print(f"{name:<45} | {m['sensitivity']*100:>5.1f}% | {m['fa_per_hour']:>5.2f}  | {m['median_delay']:>7.1f}s | {m['energy_savings_pct']:>10.1f}%")

        log_result(
            configuration=name,
            accuracy=m["accuracy"],
            sensitivity=m["sensitivity"],
            params=sum(p.numel() for p in model.parameters()),
            macs_estimate=f"{100.0 - m['energy_savings_pct']:.1f}% base ops",
            notes=f"FA/hr: {m['fa_per_hour']:.2f}, Delay: {m['median_delay']}s, Energy Saved: {m['energy_savings_pct']:.1f}%"
        )
    print("-"*80)

    # Stress Test: Electrode Contact Drift / Gain Shift Simulation
    print("\n" + "="*80)
    print("  ELECTRODE CONTACT DEGRADATION STRESS TEST (Gain Shift on chb01_04)")
    print("="*80)
    print(f"{'Gain Shift':<12} | {'Frozen False Alarms':<22} | {'Self-Calibrating False Alarms':<28} | {'Seizure Caught'}")
    print("-"*80)

    for gain in [0.5, 1.0, 2.0, 3.0]:
        m_frozen = evaluate_stream(model, X_test_raw, y_test, intervals,
                                   use_online_norm=False, use_early_exit=False,
                                   mean0=mean0, std0=std0, gain=gain)
        m_online = evaluate_stream(model, X_test_raw, y_test, intervals,
                                   use_online_norm=True, use_early_exit=False,
                                   mean0=mean0, std0=std0, gain=gain)

        seiz_caught_frozen = int(m_frozen["sensitivity"] * y_test.sum())
        seiz_caught_online = int(m_online["sensitivity"] * y_test.sum())
        total_seiz = int(y_test.sum())

        print(f"x{gain:<10.1f} | {m_frozen['false_alarm_windows']:>8} windows ({m_frozen['fa_per_hour']:.1f}/hr) | "
              f"{m_online['false_alarm_windows']:>10} windows ({m_online['fa_per_hour']:.1f}/hr) | "
              f"Frozen: {seiz_caught_frozen}/{total_seiz}, Online: {seiz_caught_online}/{total_seiz}")

    print("-"*80)
    print("\nAblation study and stress tests completed. Results appended to optimization/ablation_results.csv")


if __name__ == "__main__":
    main()
