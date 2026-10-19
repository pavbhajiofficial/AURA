import sys
sys.path.append("data_pipeline")
sys.path.append("classifier")
sys.path.append("optimization")

import os
import numpy as np
import torch

from windowing import build_dataset, parse_summary_file
from features import dwt_features_sequential, apply_normalizer
from fastgrnn_model import train_fastgrnn
from onset_latency import get_seizure_probs, compute_onset_latency, summarize_latencies
from temporal_smoothing import compare_smoothing, apply_hysteresis, false_alarm_rate
from calibration import TemperatureScaler, expected_calibration_error
from evaluation import evaluate
from ablation_table import log_result

WINDOW_SEC = 4
DATA_DIR = "data/chb01"
SUMMARY = f"{DATA_DIR}/chb01-summary.txt"
TEST_FILES = ["chb01_04.edf", "chb01_26.edf"]
CALIB_FILES = ["chb01_21.edf"]
THRESHOLD = 0.5


def load_recording(name, mean, std):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        print(f"SKIP {name}: file not found")
        return None
    try:
        X, y = build_dataset(path, SUMMARY, window_sec=WINDOW_SEC, stride_sec=1.0,
                             feature_fn=dwt_features_sequential, channel_mode="bte")
    except Exception as e:
        print(f"SKIP {name}: unreadable ({type(e).__name__}) -- likely an incomplete download")
        return None
    return apply_normalizer(X, mean, std), y, parse_summary_file(SUMMARY, name)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing advanced metrics on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    X_train = np.load("data_pipeline/features_out/X_seq.npy")
    y_train = np.load("data_pipeline/features_out/y.npy")
    groups_train = np.load("data_pipeline/features_out/groups.npy") if os.path.exists("data_pipeline/features_out/groups.npy") else None
    stats = np.load("data_pipeline/features_out/norm_stats.npz")
    mean, std = stats["mean"], stats["std"]
    print(f"Training windows: {len(y_train)} ({int(y_train.sum())} seizure)")
    model, _, _ = train_fastgrnn(X_train, y_train, groups=groups_train, device=device)


    tests = []
    for name in TEST_FILES:
        rec = load_recording(name, mean, std)
        if rec is not None:
            tests.append((name, *rec))
    if not tests:
        print("No usable test files. Check the downloads (ls -lh data/chb01) and re-run.")
        return

    X_test_all = np.concatenate([t[1] for t in tests])
    y_test_all = np.concatenate([t[2] for t in tests])
    probs = [get_seizure_probs(model, t[1], device=device) for t in tests]
    preds = [(p >= THRESHOLD).astype(int) for p in probs]

    print("\n=== Held-out window-level metrics ===")
    m = evaluate(y_test_all, np.concatenate(preds), model_name="FastGRNN on held-out files")
    log_result("FastGRNN, held-out recordings (window-level)", m["accuracy"], m["sensitivity"],
               params=sum(p.numel() for p in model.parameters()), macs_estimate="N/A",
               notes=f"Train 4 files, test {[t[0] for t in tests]}, threshold {THRESHOLD}")

    print("\n=== Onset-to-detection latency ===")
    all_latencies = []
    for (name, _, _, intervals), pr in zip(tests, preds):
        all_latencies.extend(compute_onset_latency(pr, window_sec=WINDOW_SEC, seizure_intervals=intervals, stride_sec=1.0))
    latency_summary = summarize_latencies(all_latencies)
    log_result("FastGRNN + onset latency metric", accuracy="N/A", sensitivity="N/A",
               params="N/A", macs_estimate="N/A",
               notes=f"Median latency: {latency_summary['median_latency']} sec, "
                     f"missed: {latency_summary['n_missed']}/{latency_summary['n_seizures']}")

    print("\n=== Temporal smoothing (hysteresis) ===")
    smoothing = compare_smoothing(np.concatenate(preds), y_test_all, consecutive_required=2)
    log_result("FastGRNN + temporal smoothing", accuracy="N/A", sensitivity="N/A",
               params="N/A", macs_estimate="N/A",
               notes=f"False alarm rate {smoothing['raw_false_alarm_rate']} -> "
                     f"{smoothing['smoothed_false_alarm_rate']}")

    print("\n=== Threshold sweep (information only) ===")
    print("thr   detected  false-alarm-rate (raw -> smoothed)")
    for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        lat, raw_pred = [], []
        for (name, _, _, intervals), p in zip(tests, probs):
            pr = (p >= thr).astype(int)
            raw_pred.append(pr)
            lat.extend(compute_onset_latency(pr, window_sec=WINDOW_SEC, seizure_intervals=intervals, stride_sec=1.0))
        det = sum(l is not None for l in lat)
        rp = np.concatenate(raw_pred)
        far_raw = false_alarm_rate(rp, y_test_all)
        far_sm = false_alarm_rate(apply_hysteresis(rp, 2), y_test_all)
        print(f"{thr:.1f}   {det}/{len(lat)}      {far_raw:.4f} -> {far_sm:.4f}")

    print("\n=== Confidence calibration ===")
    calib = [load_recording(n, mean, std) for n in CALIB_FILES]
    calib = [c for c in calib if c is not None]
    if not calib:
        print("No usable calibration file -- skipping. (Needs chb01_21.edf fully downloaded.)")
        return
    X_val = np.concatenate([c[0] for c in calib])
    y_val = np.concatenate([c[1] for c in calib])

    with torch.no_grad():
        raw_probs = torch.softmax(model(torch.tensor(X_test_all, dtype=torch.float32, device=device)), dim=1).cpu().numpy()
    ece_before = expected_calibration_error(
        raw_probs.max(axis=1), (raw_probs.argmax(axis=1) == y_test_all).astype(float))

    scaler = TemperatureScaler(model)
    scaler.fit(X_val, y_val, device=device)

    with torch.no_grad():
        cal_probs = torch.softmax(scaler(torch.tensor(X_test_all, dtype=torch.float32, device=device)), dim=1).cpu().numpy()
    ece_after = expected_calibration_error(
        cal_probs.max(axis=1), (cal_probs.argmax(axis=1) == y_test_all).astype(float))

    print(f"Expected Calibration Error before: {ece_before:.4f}")
    print(f"Expected Calibration Error after:  {ece_after:.4f}")
    log_result("FastGRNN + temperature calibration", accuracy="N/A", sensitivity="N/A",
               params="N/A", macs_estimate="N/A",
               notes=f"ECE {ece_before:.4f} -> {ece_after:.4f}")


if __name__ == "__main__":
    main()