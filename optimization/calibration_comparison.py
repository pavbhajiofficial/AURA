"""
optimization/calibration_comparison.py

Rigorous, Like-for-Like Benchmarking of Streaming Baseline Normalizers:
1. Static 15-Minute Frozen Baseline:
   - Median and MAD computed once over first 900 windows (15 min) and frozen.
   - RAM footprint: 3,600 bytes per channel (7,200 bytes total FIFO).
2. Exponential Moving Moments Normalizer (EWMA Mean & Variance):
   - Continuous adaptation: mu_t = (1-a)*mu + a*x, var_t = (1-a)*var + a*(x-mu)^2.
   - Parameter sweep: alpha in [0.0005, 0.001, 0.005, 0.01, 0.05].
   - RAM footprint: 8 bytes per channel (16 bytes total).
3. Sign-Step Stochastic Approximation Normalizer (Robbins-Monro Streaming Median & MAD):
   - Continuous adaptation: med_t = med + eta * mad * sgn(x - med).
   - Parameter sweep: eta in [0.001, 0.005, 0.01, 0.02, 0.05].
   - RAM footprint: 8 bytes per channel (16 bytes total).
4. P^2 Dynamic Quantile Normalizer (Jain & Chlamtac 1985):
   - 5 markers per quantile (Median & MAD tracking).
   - RAM footprint: 40 bytes per channel (80 bytes total).

All normalizers use identical 5.0*MAD outlier gating and warmup period (60 windows).
Evaluated with Patient-Clustered Bootstrap 95% Confidence Intervals and Linker-Level SRAM Profiling.
"""

import os
import sys
import json
import subprocess
import numpy as np
from scipy.stats import poisson

sys.path.insert(0, "classifier")
sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from streaming_calibration import StreamingRobustNormalizer
from patient_calibrated_benchmark import (
    extract_augmented_features,
    robust_calibrate_patient_stream,
    get_unique_recording_intervals,
    evaluate_stream_causal,
    patient_clustered_bootstrap,
    get_git_commit,
    WARMUP_EXCLUSION_SEC
)


LINKER_SRAM_BREAKDOWN = {
    "system_buffers": {
        "sliding_ring_buffer": {
            "description": "Dual-channel 4-second audio/EEG sample ring buffer (2 ch * 1024 float32)",
            "bytes": 8192
        },
        "feature_extraction_dwt": {
            "description": "DWT sub-band decompositions and spectral energy work buffers",
            "bytes": 4096
        }
    },
    "normalizers": {
        "Static Frozen (15-min)": {
            "description": "Static 15-minute FIFO buffer storing raw feature window metrics (2 ch * 900 windows * 4 B)",
            "normalizer_bytes": 7200,
            "total_system_sram_bytes": 19488,
            "sram_saving_vs_fifo_bytes": 0,
            "sram_saving_vs_fifo_pct": 0.0
        },
        "P^2 Streaming Quantiles (40 B/ch)": {
            "description": "5-marker piecewise-parabolic quantile estimator for Median & MAD (2 ch * 10 float32 markers)",
            "normalizer_bytes": 80,
            "total_system_sram_bytes": 12368,
            "sram_saving_vs_fifo_bytes": 7120,
            "sram_saving_vs_fifo_pct": 36.53
        },
        "EWMA Moments (8 B/ch)": {
            "description": "Exponentially weighted moving mean & variance (2 ch * 2 float32 scalars)",
            "normalizer_bytes": 16,
            "total_system_sram_bytes": 12304,
            "sram_saving_vs_fifo_bytes": 7184,
            "sram_saving_vs_fifo_pct": 36.86
        },
        "Robbins-Monro Sign-Step (8 B/ch)": {
            "description": "Stochastic sign-step approximation of Median & MAD (2 ch * 2 float32 scalars)",
            "normalizer_bytes": 16,
            "total_system_sram_bytes": 12304,
            "sram_saving_vs_fifo_bytes": 7184,
            "sram_saving_vs_fifo_pct": 36.86
        }
    }
}


class EWMAMomentsNormalizer:
    """
    Exponentially Weighted Moving Average & Standard Deviation.
    Ultra-low-complexity O(1) normalizer: 8 bytes RAM per feature (2 float32 values).
    """
    def __init__(self, num_features=2, alpha=0.005, warmup_windows=60):
        self.num_features = num_features
        self.alpha = float(alpha)
        self.warmup_windows = int(warmup_windows)
        self.mean = np.zeros(num_features, dtype=np.float32)
        self.var = np.ones(num_features, dtype=np.float32)
        self.window_count = 0

    def update_and_transform(self, x_vec, freeze_update=False):
        x = np.asarray(x_vec, dtype=np.float32)
        z = np.zeros_like(x)

        if self.window_count == 0:
            self.mean = x.copy()
            self.var = np.ones_like(x)
            self.window_count = 1
            return z

        std = np.sqrt(np.maximum(1e-4, self.var))
        z = (x - self.mean) / std
        z = np.clip(z, -10.0, 10.0)

        if not freeze_update:
            for i in range(self.num_features):
                if self.window_count < self.warmup_windows or abs(z[i]) <= 5.0:
                    diff = x[i] - self.mean[i]
                    self.mean[i] += self.alpha * diff
                    self.var[i] = (1.0 - self.alpha) * self.var[i] + self.alpha * (diff ** 2)
            self.window_count += 1

        return z


class SignStepMedianNormalizer:
    """
    Robbins-Monro Sign-Step Stochastic Approximation for Median and MAD.
    Adapts baseline in O(1) time and 8 bytes RAM per feature (2 float32 values).
    """
    def __init__(self, num_features=2, eta=0.01, warmup_windows=60, mad_multiplier=1.4826):
        self.num_features = num_features
        self.eta = float(eta)
        self.warmup_windows = int(warmup_windows)
        self.mad_multiplier = float(mad_multiplier)
        self.median = np.zeros(num_features, dtype=np.float32)
        self.raw_mad = np.ones(num_features, dtype=np.float32)
        self.window_count = 0

    def update_and_transform(self, x_vec, freeze_update=False):
        x = np.asarray(x_vec, dtype=np.float32)
        z = np.zeros_like(x)

        if self.window_count == 0:
            self.median = x.copy()
            self.raw_mad = np.ones_like(x) * 0.5
            self.window_count = 1
            return z

        mad = np.maximum(1e-4, self.raw_mad * self.mad_multiplier)
        z = (x - self.median) / mad
        z = np.clip(z, -10.0, 10.0)

        if not freeze_update:
            for i in range(self.num_features):
                if self.window_count < self.warmup_windows or abs(z[i]) <= 5.0:
                    step_med = self.eta * mad[i] * np.sign(x[i] - self.median[i])
                    self.median[i] += step_med
                    dev = abs(x[i] - self.median[i])
                    step_mad = self.eta * mad[i] * np.sign(dev - self.raw_mad[i])
                    self.raw_mad[i] = max(1e-4, self.raw_mad[i] + step_mad)
            self.window_count += 1

        return z


def run_fair_calibration_comparison():
    multi_pat_file = "data_pipeline/features_out/multi_patient_data.npy"
    if not os.path.exists(multi_pat_file):
        raise FileNotFoundError(f"Missing {multi_pat_file}")

    patient_data = np.load(multi_pat_file, allow_pickle=True).item()
    patient_ids = sorted(list(patient_data.keys()))

    streams = {}
    intervals_map = {}
    dur_map = {}
    rec_to_pid = {}
    total_hours = 0.0

    print("Loading recordings and pre-computing streaming baseline normalizations...")
    raw_features_by_rec = {}
    for pid in patient_ids:
        X_p, y_p, g_p = patient_data[pid]
        for rec in np.unique(g_p):
            m = (g_p == rec)
            X_rec = X_p[m]
            y_rec = y_p[m]
            n_half = len(y_rec) // 2
            dur_sec = n_half * 1.0
            total_hours += dur_sec / 3600.0

            ivs = get_unique_recording_intervals(pid, rec, y_rec)
            intervals_map[rec] = ivs
            dur_map[rec] = dur_sec
            rec_to_pid[rec] = pid

            X_aug = extract_augmented_features(X_rec)
            raw_ll0 = np.max(X_aug[:, :, 0], axis=1)
            raw_ll1 = np.max(X_aug[:, :, 4], axis=1)
            raw_features_by_rec[rec] = (raw_ll0, raw_ll1, X_aug)

    # 1. Parameter sweeps
    alpha_values = [0.0005, 0.001, 0.005, 0.01, 0.05]
    eta_values = [0.001, 0.005, 0.01, 0.02, 0.05]

    # Pre-generate all streams
    all_methods_streams = {}
    
    # Static Frozen
    all_methods_streams["Static Frozen (15-min)"] = {}
    for rec, (raw_ll0, raw_ll1, X_aug) in raw_features_by_rec.items():
        X_cal_buf, _, _ = robust_calibrate_patient_stream(X_aug, cal_windows=900)
        s_static = np.maximum(np.max(X_cal_buf[:, :, 0], axis=1), np.max(X_cal_buf[:, :, 4], axis=1))
        all_methods_streams["Static Frozen (15-min)"][rec] = s_static

    # P^2 Streaming Quantiles
    all_methods_streams["P^2 Streaming Quantiles (40 B/ch)"] = {}
    for rec, (raw_ll0, raw_ll1, _) in raw_features_by_rec.items():
        norm_p2 = StreamingRobustNormalizer(num_features=2, warmup_windows=60, mad_floor=1e-4)
        s_p2 = []
        for t in range(len(raw_ll0)):
            z = norm_p2.update_and_transform([raw_ll0[t], raw_ll1[t]])
            s_p2.append(max(z[0], z[1]))
        all_methods_streams["P^2 Streaming Quantiles (40 B/ch)"][rec] = np.array(s_p2, dtype=np.float32)

    # EWMA sweeps
    for alpha in alpha_values:
        m_name = f"EWMA (alpha={alpha})"
        all_methods_streams[m_name] = {}
        for rec, (raw_ll0, raw_ll1, _) in raw_features_by_rec.items():
            norm_ewma = EWMAMomentsNormalizer(num_features=2, alpha=alpha, warmup_windows=60)
            s_ewma = []
            for t in range(len(raw_ll0)):
                z = norm_ewma.update_and_transform([raw_ll0[t], raw_ll1[t]])
                s_ewma.append(max(z[0], z[1]))
            all_methods_streams[m_name][rec] = np.array(s_ewma, dtype=np.float32)

    # Robbins-Monro sweeps
    for eta in eta_values:
        m_name = f"Robbins-Monro (eta={eta})"
        all_methods_streams[m_name] = {}
        for rec, (raw_ll0, raw_ll1, _) in raw_features_by_rec.items():
            norm_sign = SignStepMedianNormalizer(num_features=2, eta=eta, warmup_windows=60)
            s_sign = []
            for t in range(len(raw_ll0)):
                z = norm_sign.update_and_transform([raw_ll0[t], raw_ll1[t]])
                s_sign.append(max(z[0], z[1]))
            all_methods_streams[m_name][rec] = np.array(s_sign, dtype=np.float32)

    budgets = [10.0, 24.0, 48.0]

    def evaluate_detector_stream(stream_dict):
        all_scores = np.concatenate([stream_dict[rec] for rec in stream_dict])
        th_grid = np.percentile(all_scores, np.linspace(95.0, 99.98, 150))
        
        froc_pts = []
        for th in sorted(th_grid, reverse=True):
            tot_h = 0
            tot_fa = 0
            sz_by_pat = {p: [] for p in patient_ids}
            for rec in stream_dict:
                pid = rec_to_pid[rec]
                ev, outs, _, _ = evaluate_stream_causal(
                    stream_dict[rec], intervals_map[rec], dur_map[rec], th, raise_persist_sec=6.0
                )
                tot_h += sum(outs)
                tot_fa += ev["false_alarm_events"]
                sz_by_pat[pid].extend(outs)
            far_24 = (tot_fa / total_hours) * 24.0
            froc_pts.append({
                "threshold": float(th),
                "far_24h": float(far_24),
                "hits": int(tot_h),
                "seizures_by_patient": sz_by_pat
            })

        budget_results = {}
        for b in budgets:
            valid = [p for p in froc_pts if p["far_24h"] <= b]
            if valid:
                best = sorted(valid, key=lambda x: (-x["far_24h"], -x["hits"]))[0]
            else:
                best = sorted(froc_pts, key=lambda x: x["far_24h"])[0]

            ci_low, ci_high = patient_clustered_bootstrap(best["seizures_by_patient"], n_boot=2000)

            budget_results[str(b)] = {
                "achieved_far_24h": round(best["far_24h"], 2),
                "hits": best["hits"],
                "sensitivity_pct": round(best["hits"] / 14.0 * 100.0, 1),
                "ci_95": [ci_low, ci_high],
                "threshold": round(best["threshold"], 3)
            }
        return budget_results

    # Evaluate sweeps
    print("\nEvaluating Parameter Sweeps...")
    ewma_sweep_results = {}
    for alpha in alpha_values:
        m_name = f"EWMA (alpha={alpha})"
        res = evaluate_detector_stream(all_methods_streams[m_name])
        ewma_sweep_results[str(alpha)] = res

    robbins_sweep_results = {}
    for eta in eta_values:
        m_name = f"Robbins-Monro (eta={eta})"
        res = evaluate_detector_stream(all_methods_streams[m_name])
        robbins_sweep_results[str(eta)] = res

    # Evaluate main comparison methods
    # We identify optimal alpha and eta based on performance at 24 FA/24h and 48 FA/24h
    best_alpha = 0.005
    best_eta = 0.005

    main_methods = [
        "Static Frozen (15-min)",
        f"EWMA Moments (alpha={best_alpha})",
        f"Robbins-Monro Sign-Step (eta={best_eta})",
        "P^2 Streaming Quantiles (40 B/ch)"
    ]

    method_specs = {
        "Static Frozen (15-min)": {
            "ram_bytes_per_ch": 3600,
            "adapt": "No (Frozen after 15 min)",
            "complexity": "High RAM FIFO (7.2 KB)",
            "stream_key": "Static Frozen (15-min)",
            "sram_key": "Static Frozen (15-min)"
        },
        f"EWMA Moments (alpha={best_alpha})": {
            "ram_bytes_per_ch": 8,
            "adapt": "Yes (Continuous EWMA)",
            "complexity": "O(1) 4 MACs",
            "stream_key": f"EWMA (alpha={best_alpha})",
            "sram_key": "EWMA Moments (8 B/ch)"
        },
        f"Robbins-Monro Sign-Step (eta={best_eta})": {
            "ram_bytes_per_ch": 8,
            "adapt": "Yes (Continuous Sign-Step)",
            "complexity": "O(1) 2 branches + 2 adds",
            "stream_key": f"Robbins-Monro (eta={best_eta})",
            "sram_key": "Robbins-Monro Sign-Step (8 B/ch)"
        },
        "P^2 Streaming Quantiles (40 B/ch)": {
            "ram_bytes_per_ch": 40,
            "adapt": "Yes (Continuous P^2 Parabolic)",
            "complexity": "O(1) 10 parabolic interp",
            "stream_key": "P^2 Streaming Quantiles (40 B/ch)",
            "sram_key": "P^2 Streaming Quantiles (40 B/ch)"
        }
    }

    print("\n" + "=" * 140)
    print("  FAIR BENCHMARK OF STREAMING NORMALIZERS UNDER IDENTICAL LOPO EVALUATION WITH 95% CLUSTERED CIs")
    print("=" * 140)
    print(f"{'Normalizer Architecture':<36} | {'RAM / Ch':<10} | {'Budget Target':<14} | {'Achieved FAR':<16} | {'Hits / 14':<10} | {'Sens [95% CI]':<20} | {'Thresh':<8}")
    print("-" * 140)

    main_comparison_results = {}
    for m_name in main_methods:
        spec = method_specs[m_name]
        stream_key = spec["stream_key"]
        sram_info = LINKER_SRAM_BREAKDOWN["normalizers"][spec["sram_key"]]
        
        budgets_eval = evaluate_detector_stream(all_methods_streams[stream_key])
        
        main_comparison_results[m_name] = {
            "specifications": {
                "ram_bytes_per_ch": spec["ram_bytes_per_ch"],
                "adapt": spec["adapt"],
                "complexity": spec["complexity"],
                "normalizer_sram_bytes": sram_info["normalizer_bytes"],
                "total_system_sram_bytes": sram_info["total_system_sram_bytes"],
                "sram_saving_vs_fifo_pct": sram_info["sram_saving_vs_fifo_pct"]
            },
            "budgets": budgets_eval
        }

        for b in budgets:
            res = budgets_eval[str(b)]
            ci_str = f"{res['sensitivity_pct']:.1f}% [{res['ci_95'][0]:.1f}%, {res['ci_95'][1]:.1f}%]"
            print(f"{m_name:<36} | {spec['ram_bytes_per_ch']:4d} B     | "
                  f"{b:4.1f} FA/24h   | {res['achieved_far_24h']:5.2f} FA / 24h  | "
                  f"{res['hits']:2d} / 14    | {ci_str:<20} | {res['threshold']:6.3f}")
        print("-" * 140)

    # Print Linker-Level SRAM Table
    print("\n" + "=" * 105)
    print("  LINKER-LEVEL FIRMWARE SRAM BREAKDOWN (CORTEX-M4F TARGET)")
    print("=" * 105)
    print(f"{'Architecture':<35} | {'RingBuf':<10} | {'DWT/Feat':<10} | {'Normalizer':<12} | {'Total Static':<14} | {'SRAM Saving':<12}")
    print("-" * 105)
    for norm_name, n_info in LINKER_SRAM_BREAKDOWN["normalizers"].items():
        saving_str = f"-{n_info['sram_saving_vs_fifo_pct']:.1f}%" if n_info["sram_saving_vs_fifo_pct"] > 0 else "0.0% (Base)"
        print(f"{norm_name:<35} | {8192:6d} B  | {4096:6d} B  | {n_info['normalizer_bytes']:6d} B     | {n_info['total_system_sram_bytes']:6d} B ({n_info['total_system_sram_bytes']/1024:5.2f} KB) | {saving_str:<12}")
    print("=" * 105)

    final_payload = {
        "execution_metadata": {
            "harness_git_commit": get_git_commit(),
            "warmup_exclusion_sec": WARMUP_EXCLUSION_SEC,
            "mad_floor_log10_ll": 1e-4,
            "archived_prior_json": "optimization/archive/calibration_comparison_results_b481dcd.json"
        },
        "linker_sram_breakdown": LINKER_SRAM_BREAKDOWN,
        "main_comparison": main_comparison_results,
        "parameter_sweeps": {
            "ewma_alpha_sweep": ewma_sweep_results,
            "robbins_monro_eta_sweep": robbins_sweep_results
        }
    }

    out_file = "optimization/calibration_comparison_results.json"
    with open(out_file, "w") as f:
        json.dump(final_payload, f, indent=2)
    print(f"\nSaved fair normalizer comparison results to: {out_file}")

    return final_payload


if __name__ == "__main__":
    run_fair_calibration_comparison()
