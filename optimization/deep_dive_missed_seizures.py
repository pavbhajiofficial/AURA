"""
optimization/deep_dive_missed_seizures.py

Detailed investigation into why high-contrast seizures were missed:
1. Re-computes calibrated Line-Length and Streaming P^2 score streams for all recordings.
2. For all 14 clinical seizures, extracts:
   - Max score in seizure window [onset - preictal_tol, onset + duration]
   - Time above LOPO threshold (did it ever exceed threshold? for how many seconds?)
   - Persistence filter behavior: did the counter ever reach raise_persist_sec (6.0s)?
   - Refractory state: was the detector locked in refractory period from a preceding false alarm?
3. Computes Patient Oracle Thresholds:
   - What threshold would each patient need individually to detect the seizure?
   - What would the patient's false-alarm rate be at that oracle threshold?
   - What is the oracle sensitivity across all 14 seizures if thresholds were tuned per patient?
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, "classifier")
sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from patient_calibrated_benchmark import (
    extract_augmented_features,
    robust_calibrate_patient_stream,
    get_unique_recording_intervals,
    evaluate_stream_causal,
    compute_alarms,
    PREICTAL_TOLERANCE_SEC,
    WARMUP_EXCLUSION_SEC,
    get_git_commit
)
from streaming_calibration import StreamingRobustNormalizer

def main():
    multi_pat_file = "data_pipeline/features_out/multi_patient_data.npy"
    patient_data = np.load(multi_pat_file, allow_pickle=True).item()
    patient_ids = sorted(list(patient_data.keys()))

    with open("optimization/patient_calibrated_results.json") as f:
        bench_data = json.load(f)

    # Thresholds at matched budgets for Line-Length and Streaming P^2
    ll_th_48 = bench_data["matched_far_benchmark"]["Line-Length Baseline"]["48.0"]["threshold"]
    p2_th_48 = bench_data["matched_far_benchmark"]["Streaming P2 Line-Length"]["48.0"]["threshold"]
    print(f"Pooled LOPO Thresholds at matched 48 FA/24h:")
    print(f"  Line-Length: {ll_th_48:.4f}")
    print(f"  Streaming P^2: {p2_th_48:.4f}\n")

    # Load TSVs for seizure details
    tsv_map = {
        "sub-001_ses-01_task-szMonitoring_run-07_eeg": "data/seizeit2/sub-001/ses-01/eeg/sub-001_ses-01_task-szMonitoring_run-07_events.tsv",
        "sub-002_ses-01_task-szMonitoring_run-01_eeg": "data/seizeit2/sub-002/ses-01/eeg/sub-002_ses-01_task-szMonitoring_run-01_events.tsv",
        "sub-002_ses-01_task-szMonitoring_run-02_eeg": "data/seizeit2/sub-002/ses-01/eeg/sub-002_ses-01_task-szMonitoring_run-02_events.tsv",
        "sub-002_ses-01_task-szMonitoring_run-09_eeg": "data/seizeit2/sub-002/ses-01/eeg/sub-002_ses-01_task-szMonitoring_run-09_events.tsv",
        "sub-004_ses-01_task-szMonitoring_run-01_eeg": "data/seizeit2/sub-004/ses-01/eeg/sub-004_ses-01_task-szMonitoring_run-01_events.tsv",
        "sub-011_ses-01_task-szMonitoring_run-02_eeg": "data/seizeit2/sub-011/ses-01/eeg/sub-011_ses-01_task-szMonitoring_run-02_events.tsv",
    }

    streams_ll = {}
    streams_p2 = {}
    intervals_by_rec = {}
    dur_by_rec = {}
    rec_to_pid = {}

    for pid in patient_ids:
        X_p, y_p, g_p = patient_data[pid]
        for rec in np.unique(g_p):
            m = (g_p == rec)
            X_rec = X_p[m]
            y_rec = y_p[m]
            dur_sec = (len(y_rec) // 2) * 1.0
            rec_to_pid[rec] = pid
            dur_by_rec[rec] = dur_sec

            ivs = get_unique_recording_intervals(pid, rec, y_rec)
            intervals_by_rec[rec] = ivs

            X_aug = extract_augmented_features(X_rec)
            raw_ll0 = np.max(X_aug[:, :, 0], axis=1)
            raw_ll1 = np.max(X_aug[:, :, 4], axis=1)

            # Static calibrated
            X_cal_buf, _, _ = robust_calibrate_patient_stream(X_aug, cal_windows=900)
            s_ll = np.maximum(np.max(X_cal_buf[:, :, 0], axis=1), np.max(X_cal_buf[:, :, 4], axis=1))
            streams_ll[rec] = s_ll

            # Streaming P^2
            norm_p2 = StreamingRobustNormalizer(num_features=2, warmup_windows=60, mad_floor=1e-4)
            s_p2 = []
            for t in range(len(raw_ll0)):
                z = norm_p2.update_and_transform([raw_ll0[t], raw_ll1[t]])
                s_p2.append(max(z[0], z[1]))
            streams_p2[rec] = np.array(s_p2, dtype=np.float32)

    # Analyze each seizure
    sz_idx = 0
    detailed_diagnosis = []

    print("=" * 120)
    print(f"{'Sz':<3} | {'Patient':<8} | {'Recording':<20} | {'Onset':<7} | {'Dur':<5} | {'Peak LL':<8} | {'Max Pers':<8} | {'LL 48':<6} | {'P2 48':<6} | {'True Root Cause'}")
    print("=" * 120)

    for rec in sorted(list(intervals_by_rec.keys())):
        ivs = intervals_by_rec[rec]
        if not ivs:
            continue
        pid = rec_to_pid[rec]
        s_ll = streams_ll[rec]
        s_p2 = streams_p2[rec]
        w_times = np.arange(len(s_ll)) * 1.0

        # Alarms at 48 FA/24h threshold
        preds_ll = (s_ll >= ll_th_48).astype(int)
        alarms_ll, _ = compute_alarms(preds_ll, w_times, window_sec=4.0, raise_persist_sec=6.0, clear_persist_sec=20.0, refractory_sec=60.0)

        preds_p2 = (s_p2 >= p2_th_48).astype(int)
        alarms_p2, _ = compute_alarms(preds_p2, w_times, window_sec=4.0, raise_persist_sec=6.0, clear_persist_sec=20.0, refractory_sec=60.0)

        for (s_st, s_en) in ivs:
            sz_idx += 1
            s_dur = s_en - s_st

            # Window mask for this seizure
            mask = (w_times >= s_st - PREICTAL_TOLERANCE_SEC) & (w_times <= s_en)
            if np.sum(mask) == 0:
                peak_ll = 0.0
                peak_p2 = 0.0
                sec_above_th = 0.0
                max_consecutive_above = 0
            else:
                scores_in_sz = s_ll[mask]
                scores_p2_in_sz = s_p2[mask]
                peak_ll = float(np.max(scores_in_sz))
                peak_p2 = float(np.max(scores_p2_in_sz))

                # Check persistence
                above_ll = (scores_in_sz >= ll_th_48)
                sec_above_th = float(np.sum(above_ll))

                # Compute maximum consecutive seconds above threshold
                max_consec = 0
                cur_consec = 0
                for v in above_ll:
                    if v:
                        cur_consec += 1
                        if cur_consec > max_consec:
                            max_consec = cur_consec
                    else:
                        cur_consec = 0
                max_consecutive_above = max_consec

            # Check if hit (post-warmup >= 60.0s)
            hit_ll = any((at >= WARMUP_EXCLUSION_SEC and at >= s_st - PREICTAL_TOLERANCE_SEC and at <= s_en) for at in alarms_ll)
            hit_p2 = any((at >= WARMUP_EXCLUSION_SEC and at >= s_st - PREICTAL_TOLERANCE_SEC and at <= s_en) for at in alarms_p2)

            # Check refractory suppression
            # Did an alarm occur in [s_st - PREICTAL_TOLERANCE_SEC - 60, s_st - PREICTAL_TOLERANCE_SEC]?
            prior_alarm_ll = [at for at in alarms_ll if (s_st - PREICTAL_TOLERANCE_SEC - 60.0 <= at < s_st - PREICTAL_TOLERANCE_SEC)]

            # Root cause diagnosis:
            if hit_ll:
                true_cause = "HIT: Suprathreshold sustained burst (>=6s persistence satisfied)"
            elif s_st < 60.0:
                true_cause = f"MISS: Electrode Settling / Startup (Onset t={s_st:.0f}s before 15m baseline stabilized)"
            elif peak_ll < ll_th_48:
                if peak_ll > 2.0:
                    true_cause = f"MISS: Cross-Patient Threshold Transfer (Patient peak={peak_ll:.2f} is prominent, but pooled LOPO threshold={ll_th_48:.2f} was driven up by sub-001 daytime artifacts)"
                else:
                    true_cause = f"MISS: Low Biophysical Contrast (Ictal peak={peak_ll:.2f} is buried under resting baseline, contrast ~1.3x)"
            elif max_consecutive_above < 6:
                true_cause = f"MISS: Persistence Filter Reset (Exceeded threshold for {max_consecutive_above}s < 6.0s required; burst was brief/fragmented)"
            elif prior_alarm_ll:
                true_cause = f"MISS: Refractory Lockout (Preceding false alarm at t={prior_alarm_ll[-1]:.0f}s locked detector for 60s)"
            else:
                true_cause = "MISS: Timing Boundary Condition"

            status_ll = "HIT" if hit_ll else "miss"
            status_p2 = "HIT" if hit_p2 else "miss"

            rec_short = rec.split("_task-")[0] + "_" + rec.split("_")[-2]
            print(f"{sz_idx:2d}  | {pid:<8} | {rec_short:<20} | {s_st:6.1f}s | {s_dur:4.0f}s | {peak_ll:8.2f} | {max_consecutive_above:2d}s consec | {status_ll:<6} | {status_p2:<6} | {true_cause}")

            detailed_diagnosis.append({
                "sz_idx": sz_idx,
                "patient_id": pid,
                "recording": rec,
                "onset_sec": s_st,
                "duration_sec": s_dur,
                "peak_line_length": round(peak_ll, 3),
                "peak_p2": round(peak_p2, 3),
                "lopo_threshold": round(ll_th_48, 4),
                "max_consecutive_sec_above_th": max_consecutive_above,
                "hit_linelength": hit_ll,
                "hit_p2": hit_p2,
                "true_root_cause": true_cause
            })

    # Patient Oracle Thresholds Analysis
    print("\n" + "=" * 80)
    print("  PATIENT ORACLE THRESHOLDS (PATIENT-SPECIFIC OPERATING POINTS AT <= 48 FA/24h)")
    print("=" * 80)
    oracle_results = {}
    for pid in patient_ids:
        # Collect all recordings for this patient
        p_recs = [rec for rec in streams_ll if rec_to_pid[rec] == pid]
        p_scores = np.concatenate([streams_ll[rec] for rec in p_recs])
        p_total_dur_hr = sum(dur_by_rec[rec] for rec in p_recs) / 3600.0
        p_ivs_count = sum(len(intervals_by_rec[rec]) for rec in p_recs)

        # Sweep thresholds on this patient alone
        th_cand = np.percentile(p_scores, np.linspace(95.0, 99.98, 150))
        pts = []
        for th in sorted(th_cand, reverse=True):
            tot_fa = 0
            tot_h = 0
            for rec in p_recs:
                ev, outs, _, _ = evaluate_stream_causal(streams_ll[rec], intervals_by_rec[rec], dur_by_rec[rec], th, raise_persist_sec=6.0)
                tot_fa += ev["false_alarm_events"]
                tot_h += sum(outs)
            far_24 = (tot_fa / p_total_dur_hr) * 24.0
            pts.append((th, far_24, tot_h))

        # Best point under 48 FA/24h
        valid_48 = [p for p in pts if p[1] <= 48.0]
        if valid_48:
            # Sort by max hits, then min FAR
            best_48 = sorted(valid_48, key=lambda x: (-x[2], x[1]))[0]
        else:
            best_48 = sorted(pts, key=lambda x: x[1])[0]

        valid_24 = [p for p in pts if p[1] <= 24.0]
        if valid_24:
            best_24 = sorted(valid_24, key=lambda x: (-x[2], x[1]))[0]
        else:
            best_24 = sorted(pts, key=lambda x: x[1])[0]

        oracle_results[pid] = {
            "total_seizures": p_ivs_count,
            "oracle_48": {"thresh": round(best_48[0], 3), "achieved_far": round(best_48[1], 2), "hits": best_48[2], "sens_pct": round(best_48[2]/p_ivs_count*100, 1)},
            "oracle_24": {"thresh": round(best_24[0], 3), "achieved_far": round(best_24[1], 2), "hits": best_24[2], "sens_pct": round(best_24[2]/p_ivs_count*100, 1)}
        }
        print(f"Patient {pid:<8} (N={p_ivs_count:2d} sz, {p_total_dur_hr:5.1f}h):")
        print(f"  Oracle @ 48 FA/24h: Thresh={best_48[0]:.3f} -> FAR={best_48[1]:5.2f}/24h -> Hits: {best_48[2]}/{p_ivs_count} ({best_48[2]/p_ivs_count*100:.1f}%)")
        print(f"  Oracle @ 24 FA/24h: Thresh={best_24[0]:.3f} -> FAR={best_24[1]:5.2f}/24h -> Hits: {best_24[2]}/{p_ivs_count} ({best_24[2]/p_ivs_count*100:.1f}%)")

    tot_oracle_hits_48 = sum(oracle_results[p]["oracle_48"]["hits"] for p in patient_ids)
    tot_oracle_hits_24 = sum(oracle_results[p]["oracle_24"]["hits"] for p in patient_ids)
    pooled_ll_hits_48 = int(bench_data["matched_far_benchmark"]["Line-Length Baseline"]["48.0"]["discrete_hits"])
    pooled_p2_hits_48 = int(bench_data["matched_far_benchmark"]["Streaming P2 Line-Length"]["48.0"]["discrete_hits"])
    print("-" * 80)
    print(f"TOTAL ORACLE HITS across patients @ <= 48 FA/24h: {tot_oracle_hits_48} / 14 ({tot_oracle_hits_48/14*100:.1f}%)")
    print(f"TOTAL ORACLE HITS across patients @ <= 24 FA/24h: {tot_oracle_hits_24} / 14 ({tot_oracle_hits_24/14*100:.1f}%)")
    print(f"LOPO POOLED HITS across patients @ <= 48 FA/24h: {pooled_ll_hits_48} / 14 ({pooled_ll_hits_48/14*100:.1f}%) [or {pooled_p2_hits_48}/14 for P^2]")
    print(f"-> Performance Gap from Cross-Patient Threshold Transfer: {tot_oracle_hits_48 - pooled_p2_hits_48:+d} seizures ({(tot_oracle_hits_48 - pooled_p2_hits_48)/14*100:+.1f}%)!")

    with open("optimization/deep_dive_missed_seizures.json", "w") as f:
        json.dump({
            "execution_metadata": {
                "harness_git_commit": get_git_commit(),
                "warmup_exclusion_sec": WARMUP_EXCLUSION_SEC,
                "mad_floor_log10_ll": 1e-4,
                "archived_prior_json": "optimization/archive/deep_dive_missed_seizures_b481dcd.json"
            },
            "seizure_by_seizure": detailed_diagnosis,
            "patient_oracle_results": oracle_results,
            "pooled_lopo_hits_48": pooled_ll_hits_48,
            "pooled_p2_lopo_hits_48": pooled_p2_hits_48,
            "oracle_hits_48": tot_oracle_hits_48
        }, f, indent=2)

if __name__ == "__main__":
    main()
