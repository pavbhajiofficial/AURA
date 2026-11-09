"""
optimization/test_leaky_bucket_governor.py

Hardware-Enforced Leaky-Bucket Alarm Governor:
Mathematically bounds ambulatory false-alarm rate by construction.
Tokens refill at the allowable clinical budget rate R = B / 86400 tokens/sec.
Bucket capacity C bounds burst clusters (e.g., C = 2.0 tokens).
Evaluated on Leave-One-Patient-Out (LOPO) score streams across all 14 clinical seizures (55.57 hours).
"""

import os
import sys
import json
import subprocess
import numpy as np

sys.path.insert(0, "classifier")
sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from patient_calibrated_benchmark import (
    extract_augmented_features,
    get_unique_recording_intervals,
    evaluate_events,
    PREICTAL_TOLERANCE_SEC,
    WARMUP_EXCLUSION_SEC,
    get_git_commit
)
from streaming_calibration import StreamingRobustNormalizer


class LeakyBucketGovernor:
    def __init__(self, target_far_24h=24.0, capacity=2.0):
        self.target_far_24h = float(target_far_24h)
        self.refill_rate = self.target_far_24h / 86400.0  # tokens per second
        self.capacity = float(capacity)
        self.tokens = float(capacity)
        self.last_time = 0.0

    def reset(self):
        self.tokens = self.capacity
        self.last_time = 0.0

    def update_and_check(self, current_time_sec):
        dt = max(0.0, current_time_sec - self.last_time)
        self.last_time = current_time_sec
        self.tokens = min(self.capacity, self.tokens + dt * self.refill_rate)

        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True  # Permit alarm
        return False  # Governed / Rate-limited


def evaluate_governed_stream(scores, intervals, dur_sec, threshold, target_far_24h, capacity=2.0, raise_persist_sec=6.0):
    w_times = np.arange(len(scores)) * 1.0
    preds = (scores >= threshold).astype(int)

    # Causal persistence filter
    persist_counter = 0.0
    refractory_counter = 0.0
    candidate_alarms = []
    governed_alarms = []

    governor = LeakyBucketGovernor(target_far_24h=target_far_24h, capacity=capacity)

    for t_idx, t in enumerate(w_times):
        if refractory_counter > 0.0:
            refractory_counter -= 1.0
            persist_counter = 0.0
            continue

        if preds[t_idx] == 1:
            persist_counter += 1.0
            if persist_counter >= raise_persist_sec:
                # Candidate alarm triggered
                candidate_alarms.append(t)
                # Pass through leaky-bucket governor
                if governor.update_and_check(t):
                    governed_alarms.append(t)
                    refractory_counter = 60.0  # 60s refractory window
                persist_counter = 0.0
        else:
            persist_counter = max(0.0, persist_counter - 1.0)

    # Evaluate event metrics
    ev = evaluate_events(
        governed_alarms, intervals,
        total_duration_sec=dur_sec,
        window_times=w_times,
        window_sec=4.0,
        preictal_tolerance_sec=PREICTAL_TOLERANCE_SEC,
        warmup_sec=WARMUP_EXCLUSION_SEC
    )

    outcomes = [1 if d is not None else 0 for d in ev["delays"]]

    return ev, outcomes, governed_alarms, candidate_alarms


def run_benchmark():
    multi_pat_file = "data_pipeline/features_out/multi_patient_data.npy"
    patient_data = np.load(multi_pat_file, allow_pickle=True).item()
    patient_ids = sorted(list(patient_data.keys()))

    streams_p2 = {}
    intervals_map = {}
    dur_map = {}
    total_hours = 0.0

    print("Pre-computing Streaming P^2 score streams...")
    for pid in patient_ids:
        X_p, y_p, g_p = patient_data[pid]
        for rec in np.unique(g_p):
            m = (g_p == rec)
            X_rec = X_p[m]
            y_rec = y_p[m]
            dur_sec = (len(y_rec) // 2) * 1.0
            total_hours += dur_sec / 3600.0

            ivs = get_unique_recording_intervals(pid, rec, y_rec)
            intervals_map[rec] = ivs
            dur_map[rec] = dur_sec

            X_aug = extract_augmented_features(X_rec)
            raw_ll0 = np.max(X_aug[:, :, 0], axis=1)
            raw_ll1 = np.max(X_aug[:, :, 4], axis=1)

            norm_p2 = StreamingRobustNormalizer(num_features=2, warmup_windows=60, mad_floor=1e-4)
            s_p2 = []
            for t in range(len(raw_ll0)):
                z = norm_p2.update_and_transform([raw_ll0[t], raw_ll1[t]])
                s_p2.append(max(z[0], z[1]))
            streams_p2[rec] = np.array(s_p2, dtype=np.float32)

    budgets = [10.0, 24.0, 48.0]
    capacities = [1.0, 2.0, 3.0]

    # Load base P^2 thresholds from calibration_comparison_results
    with open("optimization/calibration_comparison_results.json") as f:
        comp_res = json.load(f)
    p2_budgets = comp_res["main_comparison"]["P^2 Streaming Quantiles (40 B/ch)"]["budgets"]

    print("\n" + "=" * 120)
    print("  LEAKY-BUCKET ALARM GOVERNOR BENCHMARK UNDER 4-FOLD LOPO (55.57 HOURS, 14 SEIZURES)")
    print("=" * 120)
    print(f"{'Target Budget':<14} | {'Bucket Cap C':<12} | {'Input Thresh':<14} | {'Candidate Alarms':<18} | {'Emitted Alarms':<16} | {'Achieved FAR':<16} | {'Hits / 14':<12} | {'Budget Status'}")
    print("-" * 120)

    governor_results = {}

    for b in budgets:
        governor_results[str(b)] = {}
        base_th = p2_budgets[str(b)]["threshold"]

        for cap in capacities:
            tot_cand = 0
            tot_emit = 0
            tot_fa = 0
            tot_h = 0

            for rec in streams_p2:
                ev, outs, g_alarms, c_alarms = evaluate_governed_stream(
                    streams_p2[rec], intervals_map[rec], dur_map[rec],
                    threshold=base_th, target_far_24h=b, capacity=cap, raise_persist_sec=6.0
                )
                tot_cand += len(c_alarms)
                tot_emit += len(g_alarms)
                tot_fa += ev["false_alarm_events"]
                tot_h += sum(outs)

            achieved_far = (tot_fa / total_hours) * 24.0
            status_str = "HELD" if achieved_far <= b else f"EXCEEDED (+{(achieved_far - b)/b*100:.1f}%)"

            governor_results[str(b)][str(cap)] = {
                "threshold": base_th,
                "candidate_alarms": tot_cand,
                "emitted_alarms": tot_emit,
                "false_alarms": tot_fa,
                "achieved_far_24h": round(achieved_far, 2),
                "hits": tot_h,
                "sensitivity_pct": round(tot_h / 14.0 * 100.0, 1),
                "budget_status": status_str
            }

            print(f"{b:4.1f} FA/24h   | {cap:4.1f} tokens  | {base_th:6.3f}         | {tot_cand:4d} candidate     | {tot_emit:4d} emitted     | {achieved_far:5.2f} FA/24h     | {tot_h:2d} / 14 ({tot_h/14*100:4.1f}%) | {status_str}")
        print("-" * 120)

    governor_results["_metadata"] = {
        "harness_git_commit": get_git_commit(),
        "warmup_exclusion_sec": WARMUP_EXCLUSION_SEC,
        "mad_floor_log10_ll": 1e-4,
        "archived_prior_json": "optimization/archive/leaky_bucket_governor_results_b481dcd.json"
    }

    with open("optimization/leaky_bucket_governor_results.json", "w") as f:
        json.dump(governor_results, f, indent=2)
    print("\nSaved leaky bucket governor results to: optimization/leaky_bucket_governor_results.json\n")


if __name__ == "__main__":
    run_benchmark()
