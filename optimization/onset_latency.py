"""
optimization/onset_latency.py

Measures a clinically meaningful metric accuracy alone doesn't capture:
how many seconds after a seizure actually starts does the system first
flag it? This needs predictions IN TIME ORDER on a continuous recording
-- not a shuffled train/test split -- so it evaluates on one full file
at a time, sequentially, exactly as a wearable would run in real life.
"""

import numpy as np
import torch


def get_seizure_probs(model, X_seq_ordered, device=None):
    if device is None:
        device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")
    with torch.no_grad():
        logits = model(torch.tensor(X_seq_ordered, dtype=torch.float32, device=device))
        return torch.softmax(logits, dim=1)[:, 1].cpu().numpy()


def get_ordered_predictions(model, X_seq_ordered, threshold=0.5, device=None):
    return (get_seizure_probs(model, X_seq_ordered, device=device) >= threshold).astype(int)




def compute_onset_latency(preds, window_sec=4, seizure_intervals=None, stride_sec=1.0, window_times=None, preictal_tolerance=30.0, seizure_class=1):
    """
    preds: array of predicted classes, one per window, IN TIME ORDER
    window_sec: window length used when building these windows
    seizure_intervals: [(start_sec, end_sec), ...] from the summary file
    stride_sec: step between consecutive windows (e.g. 1.0s for 75% overlap)
    window_times: optional array of explicit timestamps for each window
    preictal_tolerance: seconds before annotated onset where alarms count as valid early warnings
    seizure_class: which predicted label counts as "seizure detected"

    Returns a list of latencies in seconds, one per seizure in this
    recording. A missed seizure (never flagged during its own interval or tolerance)
    is recorded strictly as None. Negative latencies represent legitimate early warnings.
    """
    if seizure_intervals is None:
        seizure_intervals = []
    latencies = []
    effective_step = stride_sec if stride_sec is not None else window_sec

    for (onset, offset) in seizure_intervals:
        detected_at = None
        for i, pred in enumerate(preds):
            window_start = window_times[i] if window_times is not None else (i * effective_step)
            window_causal = window_start + float(window_sec)
            if window_causal < (onset - preictal_tolerance):
                continue
            if window_causal > offset:
                break
            if pred == seizure_class:
                detected_at = window_causal
                break
        latencies.append(float(detected_at - onset) if detected_at is not None else None)
    return latencies


def summarize_latencies(all_latencies):
    """all_latencies: flat list across every seizure/recording tested."""
    detected = [l for l in all_latencies if l is not None]
    missed = len(all_latencies) - len(detected)

    print(f"Seizures evaluated: {len(all_latencies)}")
    print(f"Detected: {len(detected)}  |  Missed entirely: {missed}")
    result = {
        "n_seizures": len(all_latencies),
        "n_detected": len(detected),
        "n_missed": missed,
        "median_latency": None,
        "mean_latency": None,
        "max_latency": None,
    }
    if detected:
        result["median_latency"] = float(np.median(detected))
        result["mean_latency"] = float(np.mean(detected))
        result["max_latency"] = float(np.max(detected))
        print(f"Median onset-to-detection latency: {result['median_latency']:.1f} sec")
        print(f"Mean onset-to-detection latency:   {result['mean_latency']:.1f} sec")
        print(f"Worst-case (max) latency:           {result['max_latency']:.1f} sec")
    return result


if __name__ == "__main__":
    print("Needs: a trained model, an ORDERED (not shuffled) sequence of windows")
    print("from one recording, and that recording's seizure_intervals from")
    print("windowing.parse_summary_file(). See run_advanced_metrics.py for full usage.")
