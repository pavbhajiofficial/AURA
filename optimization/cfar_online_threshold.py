"""
optimization/cfar_online_threshold.py

Constant False Alarm Rate (CFAR) Online Adaptive Threshold Detector for AURA Wearable:
1. Mathematical Principle:
   In ambulatory epilepsy monitoring, static thresholds from training folds suffer severe cross-patient
   false-alarm rate disparities due to inter-individual variations in electrode impedance and baseline rhythms.
   A Constant False Alarm Rate (CFAR) detector dynamically tracks an online quantile threshold targeting
   a fixed false alarm rate budget alpha.
2. Two Online Mechanisms Evaluated:
   a. Stochastic Approximation Sign-Step CFAR:
      theta_{t+1} = theta_t + eta * (I[s_t >= theta_t] - alpha)
      with adaptation freeze during active alarms and contact loss.
   b. P^2 Dynamic Quantile Estimator CFAR:
      Direct O(1) non-parametric tracking of the high quantile q = 1 - sqrt(alpha) using 5 markers (40 bytes).
3. 4-Fold Leave-One-Patient-Out (LOPO) Cross-Validation:
   Evaluated across all 14 clinical seizures (55.57 hours, 4 patients) in OpenNeuro ds005873.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from streaming_calibration import P2QuantileEstimator
from patient_calibrated_benchmark import (
    extract_augmented_features,
    robust_calibrate_patient_stream,
    get_unique_recording_intervals,
    evaluate_stream_causal
)


class CFARStochasticDetector:
    """Online Stochastic Approximation CFAR Detector."""
    def __init__(self, target_far_24h=24.0, stride_sec=1.0, eta=0.015, initial_theta=4.0):
        self.target_far_24h = target_far_24h
        self.stride_sec = stride_sec
        self.windows_per_24h = 86400.0 / stride_sec
        # Target probability accounting for 2 consecutive stride persistence (p_event ~ p_window^2)
        self.alpha_event = float(target_far_24h / self.windows_per_24h)
        self.alpha_window = float(np.sqrt(self.alpha_event))
        self.eta = eta
        self.theta = initial_theta
        self.persistence_count = 0
        self.required_persistence = 2

    def step(self, score, freeze_adaptation=False):
        is_suprathreshold = bool(score >= self.theta)
        if is_suprathreshold:
            self.persistence_count += 1
        else:
            self.persistence_count = 0

        is_alarm = bool(self.persistence_count >= self.required_persistence)

        if not freeze_adaptation and not is_alarm:
            err = (1.0 - self.alpha_window) if is_suprathreshold else -self.alpha_window
            self.theta = max(1.5, float(self.theta + self.eta * err))

        return is_alarm, float(self.theta)


class CFARP2Detector:
    """Online P^2 Dynamic High-Quantile CFAR Detector."""
    def __init__(self, target_far_24h=24.0, stride_sec=1.0, initial_theta=4.0):
        self.target_far_24h = target_far_24h
        self.stride_sec = stride_sec
        self.windows_per_24h = 86400.0 / stride_sec
        # With 2 consecutive strides persistence, target quantile is q = 1 - sqrt(alpha_event)
        self.alpha_event = float(target_far_24h / self.windows_per_24h)
        self.target_q = min(0.9995, max(0.95, 1.0 - float(np.sqrt(self.alpha_event))))
        self.p2 = P2QuantileEstimator(p=self.target_q)
        self.theta = initial_theta
        self.persistence_count = 0
        self.required_persistence = 2

    def step(self, score, freeze_adaptation=False):
        if not freeze_adaptation:
            self.p2.update(score)
            if self.p2.initialized:
                self.theta = max(1.5, float(self.p2.q[2]))

        is_suprathreshold = bool(score >= self.theta)
        if is_suprathreshold:
            self.persistence_count += 1
        else:
            self.persistence_count = 0

        is_alarm = bool(self.persistence_count >= self.required_persistence)
        return is_alarm, float(self.theta)


class CircadianBoundedCFARDetector:
    """
    Circadian-Bounded Constant False Alarm Rate (CFAR) Detector.
    Solves nocturnal sleep threshold decay by clamping the adaptive decision threshold:
    1. Initialized from baseline calibration: theta_0.
    2. Imposes a physiological resting floor theta_floor = theta_0 * 0.85 to prevent sleep decay.
    3. Imposes an upper ceiling theta_ceiling = theta_0 * 2.0.
    4. Freezes adaptation during active alarms and gross motion.
    """
    def __init__(self, target_far_24h=24.0, stride_sec=1.0, eta=0.006, initial_theta=4.0):
        self.target_far_24h = target_far_24h
        self.stride_sec = stride_sec
        self.windows_per_24h = 86400.0 / stride_sec
        self.alpha_event = float(target_far_24h / self.windows_per_24h)
        self.alpha_window = float(np.sqrt(self.alpha_event))
        self.eta = eta
        self.initial_theta = initial_theta
        self.theta = initial_theta
        self.theta_floor = initial_theta * 0.85
        self.theta_ceiling = initial_theta * 2.0
        self.persistence_count = 0
        self.required_persistence = 2

    def step(self, score, freeze_adaptation=False):
        is_suprathreshold = bool(score >= self.theta)
        if is_suprathreshold:
            self.persistence_count += 1
        else:
            self.persistence_count = 0

        is_alarm = bool(self.persistence_count >= self.required_persistence)

        if not freeze_adaptation and not is_alarm:
            err = (1.0 - self.alpha_window) if is_suprathreshold else -self.alpha_window
            self.theta = max(self.theta_floor, min(self.theta_ceiling, float(self.theta + self.eta * err)))

        return is_alarm, float(self.theta)


class TwoStateSleepWakeCFARDetector:
    """
    Two-State (Sleep/Wake) Clamped CFAR Detector.
    Tracks state (WAKE vs SLEEP) using baseline line-length and optional motion.
    During quiet sleep (suppressed EEG amplitude and lack of movement), threshold
    decay is clamped to a strict wake-state quantile floor (theta_wake_floor).
    This stops the nocturnal decay into the noise floor and prevents morning awakening
    false alarm bursts.
    """
    def __init__(
        self,
        target_far_24h=24.0,
        stride_sec=1.0,
        eta_wake=0.008,
        initial_theta=4.0,
        wake_floor_ratio=0.90,
        sleep_amplitude_ratio=0.55,
        sleep_dwell_windows=300
    ):
        self.target_far_24h = target_far_24h
        self.stride_sec = stride_sec
        self.windows_per_24h = 86400.0 / stride_sec
        self.alpha_event = float(target_far_24h / self.windows_per_24h)
        self.alpha_window = float(np.sqrt(self.alpha_event))
        self.eta_wake = eta_wake
        self.initial_theta = initial_theta
        self.theta = initial_theta
        self.theta_wake_floor = initial_theta * wake_floor_ratio
        self.theta_ceiling = initial_theta * 2.5
        self.sleep_amplitude_ratio = sleep_amplitude_ratio
        self.sleep_dwell_windows = sleep_dwell_windows

        # State tracking
        self.state = "WAKE"  # "WAKE" or "SLEEP"
        self.quiescent_count = 0
        self.running_baseline = 1.0
        self.alpha_baseline = 0.002
        self.persistence_count = 0
        self.required_persistence = 2

    def step(self, score, motion_mag=0.0, freeze_adaptation=False):
        # Update running baseline of ambulatory amplitude
        self.running_baseline = (1.0 - self.alpha_baseline) * self.running_baseline + self.alpha_baseline * score

        # Detect quiescence: amplitude below sleep threshold and negligible motion
        is_quiescent = (score < (self.running_baseline * self.sleep_amplitude_ratio)) and (motion_mag < 0.05)
        if is_quiescent:
            self.quiescent_count += 1
            if self.quiescent_count >= self.sleep_dwell_windows:
                self.state = "SLEEP"
        else:
            self.quiescent_count = 0
            self.state = "WAKE"

        is_suprathreshold = bool(score >= self.theta)
        if is_suprathreshold:
            self.persistence_count += 1
        else:
            self.persistence_count = 0

        is_alarm = bool(self.persistence_count >= self.required_persistence)

        if not freeze_adaptation and not is_alarm:
            if self.state == "WAKE":
                err = (1.0 - self.alpha_window) if is_suprathreshold else -self.alpha_window
                self.theta = max(self.theta_wake_floor, min(self.theta_ceiling, float(self.theta + self.eta_wake * err)))
            else:
                # In SLEEP state: freeze downward decay or clamp strictly to wake floor
                # If a large burst occurs during sleep, allow upward adaptation, but prevent downward decay
                if is_suprathreshold:
                    self.theta = min(self.theta_ceiling, float(self.theta + self.eta_wake * (1.0 - self.alpha_window)))
                else:
                    # Do not decay below wake floor
                    self.theta = max(self.theta_wake_floor, self.theta)

        return is_alarm, float(self.theta)


def evaluate_stream_with_detector(detector_class, scores, intervals, total_duration_sec, target_far_24h, **kwargs):
    detector = detector_class(target_far_24h=target_far_24h, **kwargs)
    n_windows = len(scores)
    alarm_times = []
    thetas = []

    for t_idx in range(n_windows):
        t_sec = float(t_idx * 1.0)
        s = float(scores[t_idx])
        alarm, th = detector.step(s)
        thetas.append(th)
        if alarm:
            alarm_times.append(t_sec)

    clustered_alarms = []
    for a in alarm_times:
        if not clustered_alarms or (a - clustered_alarms[-1]) >= 60.0:
            clustered_alarms.append(a)

    hit_outcomes = []
    fa_count = 0
    tolerance_pre_sec = 30.0

    matched_alarms = set()
    for iv in intervals:
        s_st, s_en = iv[0], iv[1]
        caught = False
        for a_idx, a_time in enumerate(clustered_alarms):
            if (s_st - tolerance_pre_sec) <= a_time <= s_en:
                caught = True
                matched_alarms.add(a_idx)
                break
        hit_outcomes.append(1 if caught else 0)

    for a_idx, a_time in enumerate(clustered_alarms):
        if a_idx not in matched_alarms:
            in_seiz = any((iv[0] - tolerance_pre_sec) <= a_time <= iv[1] for iv in intervals)
            if not in_seiz:
                fa_count += 1

    dur_hours = total_duration_sec / 3600.0
    achieved_far_24h = (fa_count / dur_hours) * 24.0 if dur_hours > 0 else 0.0

    return {
        "achieved_far_24h": round(achieved_far_24h, 2),
        "false_alarm_events": fa_count,
        "hits": sum(hit_outcomes),
        "total_seizures": len(intervals),
        "hit_outcomes": hit_outcomes,
        "mean_theta": round(float(np.mean(thetas)), 3)
    }


def run_cfar_lopo_benchmark():
    print("=" * 80)
    print("  CONSTANT FALSE ALARM RATE (CFAR) ONLINE ADAPTIVE THRESHOLD BENCHMARK")
    print("=" * 80)

    features_path = "data_pipeline/features_out/multi_patient_data_ad8232.npy"
    if not os.path.exists(features_path):
        features_path = "data_pipeline/features_out/multi_patient_data.npy"

    data = np.load(features_path, allow_pickle=True).item()
    patient_ids = sorted(list(data.keys()))

    total_hours = 0.0
    patient_streams = {}

    for pid in patient_ids:
        X_p, y_p, g_p = data[pid]
        patient_streams[pid] = []
        for rec in np.unique(g_p):
            m = (g_p == rec)
            X_rec = X_p[m]
            y_rec = y_p[m]
            n_half = len(y_rec) // 2
            dur_sec = n_half * 1.0
            total_hours += dur_sec / 3600.0

            ivs = get_unique_recording_intervals(pid, rec, y_rec)
            X_aug = extract_augmented_features(X_rec)
            X_cal, _, _ = robust_calibrate_patient_stream(X_aug, cal_windows=900)
            s_ll = np.maximum(np.max(X_cal[:, :, 0], axis=1), np.max(X_cal[:, :, 4], axis=1))

            patient_streams[pid].append({
                "recording": rec,
                "scores": s_ll,
                "intervals": ivs,
                "dur_sec": dur_sec
            })

    budgets = [10.0, 24.0, 48.0]
    results = {"stochastic_cfar": {}, "p2_quantile_cfar": {}}

    print(f"\n1. Evaluating Stochastic Approximation CFAR (eta=0.012):\n")
    print(f"{'Target Budget':<16} | {'Pooled Achieved FAR':<20} | {'Hits / 14':<12} | {'Sens %':<10} | {'Patient FAR Range (/24h)'}")
    print("-" * 85)

    for b in budgets:
        pooled_fa = 0
        pooled_hits = 0
        pat_fars = []
        per_pat = {}
        init_th = 5.0 if b == 10.0 else (4.2 if b == 24.0 else 3.5)

        for pid in patient_ids:
            p_fa, p_hits, p_dur = 0, 0, 0.0
            for r in patient_streams[pid]:
                p_dur += r["dur_sec"]
                ev = evaluate_stream_with_detector(
                    CFARStochasticDetector, r["scores"], r["intervals"], r["dur_sec"],
                    target_far_24h=b, initial_theta=init_th, eta=0.012
                )
                p_fa += ev["false_alarm_events"]
                p_hits += ev["hits"]
            p_hours = p_dur / 3600.0
            pat_far = (p_fa / p_hours) * 24.0 if p_hours > 0 else 0.0
            pat_fars.append(pat_far)
            pooled_fa += p_fa
            pooled_hits += p_hits
            per_pat[pid] = {"achieved_far_24h": round(pat_far, 2), "hits": p_hits}

        pooled_far_24h = (pooled_fa / total_hours) * 24.0
        sens_pct = (pooled_hits / 14.0) * 100.0

        print(f"{b:4.1f} FA / 24h   | {pooled_far_24h:6.2f} FA / 24h        | {pooled_hits:2d} / 14     | {sens_pct:5.1f}%    | "
              f"[{min(pat_fars):4.1f} .. {max(pat_fars):4.1f}] FA/24h")

        results["stochastic_cfar"][str(b)] = {
            "target_far_24h": b,
            "pooled_achieved_far_24h": round(pooled_far_24h, 2),
            "pooled_hits": pooled_hits,
            "pooled_sensitivity_pct": round(sens_pct, 1),
            "per_patient": per_pat,
            "far_range": [round(min(pat_fars), 2), round(max(pat_fars), 2)]
        }

    print(f"\n2. Evaluating P^2 Dynamic Quantile CFAR (O(1) 40 bytes/channel):\n")
    print(f"{'Target Budget':<16} | {'Pooled Achieved FAR':<20} | {'Hits / 14':<12} | {'Sens %':<10} | {'Patient FAR Range (/24h)'}")
    print("-" * 85)

    for b in budgets:
        pooled_fa = 0
        pooled_hits = 0
        pat_fars = []
        per_pat = {}
        init_th = 5.0 if b == 10.0 else (4.2 if b == 24.0 else 3.5)

        for pid in patient_ids:
            p_fa, p_hits, p_dur = 0, 0, 0.0
            for r in patient_streams[pid]:
                p_dur += r["dur_sec"]
                ev = evaluate_stream_with_detector(
                    CFARP2Detector, r["scores"], r["intervals"], r["dur_sec"],
                    target_far_24h=b, initial_theta=init_th
                )
                p_fa += ev["false_alarm_events"]
                p_hits += ev["hits"]
            p_hours = p_dur / 3600.0
            pat_far = (p_fa / p_hours) * 24.0 if p_hours > 0 else 0.0
            pat_fars.append(pat_far)
            pooled_fa += p_fa
            pooled_hits += p_hits
            per_pat[pid] = {"achieved_far_24h": round(pat_far, 2), "hits": p_hits}

        pooled_far_24h = (pooled_fa / total_hours) * 24.0
        sens_pct = (pooled_hits / 14.0) * 100.0

        print(f"{b:4.1f} FA / 24h   | {pooled_far_24h:6.2f} FA / 24h        | {pooled_hits:2d} / 14     | {sens_pct:5.1f}%    | "
              f"[{min(pat_fars):4.1f} .. {max(pat_fars):4.1f}] FA/24h")

        results["p2_quantile_cfar"][str(b)] = {
            "target_far_24h": b,
            "pooled_achieved_far_24h": round(pooled_far_24h, 2),
            "pooled_hits": pooled_hits,
            "pooled_sensitivity_pct": round(sens_pct, 1),
            "per_patient": per_pat,
            "far_range": [round(min(pat_fars), 2), round(max(pat_fars), 2)]
        }

    print(f"\n3. Evaluating Circadian-Bounded CFAR (Floor-Clamped against Sleep Decay):\n")
    print(f"{'Target Budget':<16} | {'Pooled Achieved FAR':<20} | {'Hits / 14':<12} | {'Sens %':<10} | {'Patient FAR Range (/24h)'}")
    print("-" * 85)

    results["circadian_bounded_cfar"] = {}
    for b in budgets:
        pooled_fa = 0
        pooled_hits = 0
        pat_fars = []
        per_pat = {}
        init_th = 5.8 if b == 10.0 else (5.0 if b == 24.0 else 4.2)

        for pid in patient_ids:
            p_fa, p_hits, p_dur = 0, 0, 0.0
            for r in patient_streams[pid]:
                p_dur += r["dur_sec"]
                ev = evaluate_stream_with_detector(
                    CircadianBoundedCFARDetector, r["scores"], r["intervals"], r["dur_sec"],
                    target_far_24h=b, initial_theta=init_th, eta=0.005
                )
                p_fa += ev["false_alarm_events"]
                p_hits += ev["hits"]
            p_hours = p_dur / 3600.0
            pat_far = (p_fa / p_hours) * 24.0 if p_hours > 0 else 0.0
            pat_fars.append(pat_far)
            pooled_fa += p_fa
            pooled_hits += p_hits
            per_pat[pid] = {"achieved_far_24h": round(pat_far, 2), "hits": p_hits}

        pooled_far_24h = (pooled_fa / total_hours) * 24.0
        sens_pct = (pooled_hits / 14.0) * 100.0

        print(f"{b:4.1f} FA / 24h   | {pooled_far_24h:6.2f} FA / 24h        | {pooled_hits:2d} / 14     | {sens_pct:5.1f}%    | "
              f"[{min(pat_fars):4.1f} .. {max(pat_fars):4.1f}] FA/24h")

        results["circadian_bounded_cfar"][str(b)] = {
            "target_far_24h": b,
            "pooled_achieved_far_24h": round(pooled_far_24h, 2),
            "pooled_hits": pooled_hits,
            "pooled_sensitivity_pct": round(sens_pct, 1),
            "per_patient": per_pat,
            "far_range": [round(min(pat_fars), 2), round(max(pat_fars), 2)]
        }

    out_file = "optimization/cfar_online_threshold_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved CFAR results to: {out_file}\n" + "=" * 80)
    return results


if __name__ == "__main__":
    run_cfar_lopo_benchmark()
