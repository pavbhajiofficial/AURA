"""
optimization/test_streaming_p2_lopo.py

Evaluates the constant-memory Streaming P^2 normalizer against the 900-window buffered normalizer
end-to-end across all 14 clinical seizures in the 4-fold LOPO dataset.
"""

import os
import sys
import numpy as np

sys.path.insert(0, "classifier")
sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from streaming_calibration import StreamingRobustNormalizer
from patient_calibrated_benchmark import (
    extract_augmented_features,
    robust_calibrate_patient_stream,
    get_unique_recording_intervals,
    evaluate_stream_causal
)

def run_streaming_p2_eval():
    multi_pat_file = "data_pipeline/features_out/multi_patient_data.npy"
    if not os.path.exists(multi_pat_file):
        print(f"File {multi_pat_file} not found.")
        return

    patient_data = np.load(multi_pat_file, allow_pickle=True).item()
    patient_ids = sorted(list(patient_data.keys()))

    buffered_scores = {}
    streaming_scores = {}
    intervals_map = {}
    dur_map = {}
    total_clinical_hours = 0.0

    for pid in patient_ids:
        X_p, y_p, g_p = patient_data[pid]
        for rec in np.unique(g_p):
            m = (g_p == rec)
            X_rec = X_p[m]
            y_rec = y_p[m]
            n_half = len(y_rec) // 2
            dur_sec = n_half * 1.0
            total_clinical_hours += dur_sec / 3600.0

            ivs = get_unique_recording_intervals(pid, rec, y_rec)
            intervals_map[rec] = ivs
            dur_map[rec] = dur_sec

            X_aug = extract_augmented_features(X_rec)
            X_cal, _, _ = robust_calibrate_patient_stream(X_aug, cal_windows=900)

            # 1. Buffered line-length
            s_buffered = np.maximum(np.max(X_cal[:, :, 0], axis=1), np.max(X_cal[:, :, 4], axis=1))
            buffered_scores[rec] = s_buffered

            # 2. Streaming P^2 normalizer
            # Raw line-length: max across 5 subbands for Ch0 and Ch1
            raw_ll0 = np.max(X_aug[:, :, 0], axis=1)
            raw_ll1 = np.max(X_aug[:, :, 4], axis=1)

            norm = StreamingRobustNormalizer(num_features=2, warmup_windows=60)
            s_stream = []
            for t in range(len(raw_ll0)):
                z = norm.update_and_transform([raw_ll0[t], raw_ll1[t]])
                s_stream.append(max(z[0], z[1]))
            streaming_scores[rec] = np.array(s_stream)

    print(f"Loaded {len(patient_ids)} patients, {total_clinical_hours:.1f} hours.")

    # Sweep thresholds for both
    for name, s_dict in [("Buffered (900-win)", buffered_scores), ("Streaming P^2 (40 B)", streaming_scores)]:
        all_s = np.concatenate(list(s_dict.values()))
        th_list = np.percentile(all_s, np.linspace(95, 99.95, 100))
        results = []
        for th in sorted(th_list, reverse=True):
            tot_hits = 0
            tot_fa = 0
            for rec, sc in s_dict.items():
                ev, outs, _, _ = evaluate_stream_causal(sc, intervals_map[rec], dur_map[rec], th, raise_persist_sec=6.0)
                tot_hits += sum(outs)
                tot_fa += ev["false_alarm_events"]
            far_24 = (tot_fa / total_clinical_hours) * 24.0
            results.append((th, far_24, tot_hits))

        print(f"\n--- FROC for {name} ---")
        for target in [10.0, 24.0, 48.0, 72.0]:
            valid = [r for r in results if r[1] <= target]
            if valid:
                best = sorted(valid, key=lambda x: (-x[1], -x[2]))[0]
                print(f"Target <= {target:4.1f} FA/24h -> Achieved {best[1]:5.2f} FA/24h | Hits: {best[2]:2d}/14 ({best[2]/14*100:4.1f}%) | Thresh: {best[0]:.3f}")

if __name__ == "__main__":
    run_streaming_p2_eval()
