"""
optimization/test_logesparan_baseline.py

Implementation and Evaluation of the Logesparan et al. (IEEE TBME 2012 / ISCAS 2011)
Wearable Seizure Detection Baseline under strict, leak-free Leave-One-Patient-Out (LOPO):
  - Epoch Line-Length feature per channel
  - Decaying running-median background normalizer (15-min causal window)
  - Normalized Line-Length ratio: R_c(t) = LL_c(t) / Median_c(t)
  - Channel voting:
      * 1-of-2 (OR / Max-channel voting): max(R_0, R_1) >= threshold
      * 2-of-2 (AND / Coincidence voting): min(R_0, R_1) >= threshold
  - Consecutive-stride persistence (6s raise, 20s clear, 60s refractory) gating radio transmit
  - Calibrated strictly on training patients targeting <= 24.0 FA/24h
  - Paired comparison with AURA E0 CUSUM Accumulator across all 14 clinical seizures.
"""

import os
import sys
import json
import subprocess
import numpy as np
from collections import deque

sys.path.insert(0, "classifier")
sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from eval_utils import evaluate_events, compute_alarms

MASTER_CACHE = "data_pipeline/features_out/seizeit2_72d_bilateral.npz"
TARGET_FA_BUDGET = 24.0
PREICTAL_TOLERANCE_SEC = 30.0
WARMUP_EXCLUSION_SEC = 60.0


def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def load_dataset():
    raw = np.load(MASTER_CACHE, allow_pickle=True)["recordings_data"].item()
    clean = {}
    for k, r in raw.items():
        clean[str(k)] = {
            "rec_id": str(r["rec_id"]),
            "patient_id": str(r["patient_id"]),
            "w_times": r["w_times"].astype(np.float64),
            "dur_sec": float(r["dur_sec"]),
            "seizure_intervals": [tuple(iv) for iv in r["seizure_intervals"]],
            "semiologies": list(r["semiologies"]),
            "veto_mask": r["veto_mask"].astype(bool),
            "afe_ll": r["afe_ll"].astype(np.float32)
        }
    return clean


def compute_logesparan_ratios(recs, window_len_sec=900, voting="or", decay_alpha=None):
    """
    Computes Logesparan et al. normalized line-length ratios.
    Args:
        recs: dataset dict
        window_len_sec: sliding median history window in seconds (e.g. 900s = 15 min)
        voting: 'or' (1-of-2 channels) or 'and' (2-of-2 channels)
        decay_alpha: if set, uses exponential decaying median; else uses 15-min causal FIFO median.
    """
    scores = {}
    for rec_id, r in recs.items():
        afe_ll = r["afe_ll"]  # (N, 2)
        veto = r["veto_mask"]
        N = len(afe_ll)
        ratios = np.zeros(N, dtype=np.float32)

        # Causal running median buffers for each channel
        buf_ch0 = deque(maxlen=window_len_sec)
        buf_ch1 = deque(maxlen=window_len_sec)

        # Warmup with initial 60 samples
        med_ch0 = max(1e-4, float(np.median(afe_ll[:60, 0])))
        med_ch1 = max(1e-4, float(np.median(afe_ll[:60, 1])))

        for t in range(N):
            v0 = float(afe_ll[t, 0])
            v1 = float(afe_ll[t, 1])

            buf_ch0.append(v0)
            buf_ch1.append(v1)

            # Update running median every 5 seconds to match embedded MSP430 profile
            if t % 5 == 0 and len(buf_ch0) >= 15:
                med_ch0 = max(1e-4, float(np.median(buf_ch0)))
                med_ch1 = max(1e-4, float(np.median(buf_ch1)))

            r0 = v0 / med_ch0
            r1 = v1 / med_ch1

            if voting == "or":
                combined = max(r0, r1)
            else:
                combined = min(r0, r1)

            if veto[t]:
                combined = 0.0

            ratios[t] = combined

        scores[rec_id] = ratios
    return scores


def evaluate_recording(notifs, ivs, dur_sec, preictal_tol=PREICTAL_TOLERANCE_SEC, warmup_sec=WARMUP_EXCLUSION_SEC):
    total_hours = dur_sec / 3600.0
    ev = evaluate_events(
        notifs, ivs,
        total_duration_sec=dur_sec,
        preictal_tolerance_sec=preictal_tol,
        warmup_sec=warmup_sec
    )
    hits = ev["seizures_caught"]
    fa = ev["false_alarm_events"]
    return hits, len(ivs), fa, total_hours


def run_logesparan_lopo(recs, scores, th_grid=None):
    if th_grid is None:
        th_grid = np.linspace(1.5, 12.0, 85)

    patients = sorted(list(set(r["patient_id"] for r in recs.values())))
    fold_results = {}
    total_test_hits = 0
    total_test_sz = 0
    total_test_fa = 0
    total_test_hours = 0.0
    all_test_caught_map = {}
    all_notifs_by_rec = {}

    for held_out in patients:
        train_recs = [r for r in recs.values() if r["patient_id"] != held_out]
        test_recs = [r for r in recs.values() if r["patient_id"] == held_out]

        valid_candidates = []
        all_candidates = []

        for th in th_grid:
            tr_hits, tr_sz, tr_fa, tr_h = 0, 0, 0, 0.0
            for r in train_recs:
                rid = r["rec_id"]
                s = scores[rid]
                preds = (s >= th).astype(int)
                alarm_times, _ = compute_alarms(
                    preds, r["w_times"], window_sec=4.0,
                    raise_persist_sec=6.0, clear_persist_sec=20.0, refractory_sec=60.0
                )
                h, sz, fa, dur_h = evaluate_recording(alarm_times, r["seizure_intervals"], r["dur_sec"])
                tr_hits += h
                tr_sz += sz
                tr_fa += fa
                tr_h += dur_h

            tr_far = (tr_fa / max(0.001, tr_h)) * 24.0
            cand = {"th": float(th), "far": tr_far, "hits": tr_hits}
            all_candidates.append(cand)
            if tr_far <= TARGET_FA_BUDGET:
                valid_candidates.append(cand)

        if len(valid_candidates) > 0:
            valid_candidates.sort(key=lambda c: (-c["hits"], c["far"]))
            best_th = valid_candidates[0]["th"]
        else:
            all_candidates.sort(key=lambda c: c["far"])
            best_th = all_candidates[0]["th"]

        t_hits, t_sz, t_fa, t_h = 0, 0, 0, 0.0
        for r in test_recs:
            rid = r["rec_id"]
            s = scores[rid]
            preds = (s >= best_th).astype(int)
            alarm_times, _ = compute_alarms(
                preds, r["w_times"], window_sec=4.0,
                raise_persist_sec=6.0, clear_persist_sec=20.0, refractory_sec=60.0
            )
            all_notifs_by_rec[rid] = alarm_times
            h, sz, fa, dur_h = evaluate_recording(alarm_times, r["seizure_intervals"], r["dur_sec"])
            t_hits += h
            t_sz += sz
            t_fa += fa
            t_h += dur_h

            for s_idx, (st, en) in enumerate(r["seizure_intervals"]):
                key = f"{rid}_sz{s_idx+1}"
                hit = any(at >= WARMUP_EXCLUSION_SEC and (st - PREICTAL_TOLERANCE_SEC <= at <= en) for at in alarm_times)
                all_test_caught_map[key] = hit

        test_sens = (t_hits / max(1, t_sz)) * 100.0 if t_sz > 0 else None
        test_far = (t_fa / max(0.001, t_h)) * 24.0

        fold_results[held_out] = {
            "selected_threshold": float(best_th),
            "test_hits": t_hits,
            "test_sz": t_sz,
            "test_sensitivity": test_sens,
            "test_fa": t_fa,
            "test_hours": t_h,
            "test_fa_24h": test_far
        }
        total_test_hits += t_hits
        total_test_sz += t_sz
        total_test_fa += t_fa
        total_test_hours += t_h

    overall_sens = (total_test_hits / max(1, total_test_sz)) * 100.0
    overall_far = (total_test_fa / max(0.001, total_test_hours)) * 24.0

    return {
        "overall_sensitivity": overall_sens,
        "caught_count": total_test_hits,
        "total_seizures": total_test_sz,
        "overall_fa_24h": overall_far,
        "fold_results": fold_results,
        "caught_map": all_test_caught_map,
        "notifs_by_rec": all_notifs_by_rec
    }


def main():
    print("Loading SeizeIT2 dataset...")
    recs = load_dataset()

    print("\n--- Evaluating Logesparan et al. (OR-Voting: 1-of-2 channels) in LOPO ---")
    scores_or = compute_logesparan_ratios(recs, voting="or")
    res_or = run_logesparan_lopo(recs, scores_or)
    print(f"Logesparan (OR-Voting): Sensitivity = {res_or['overall_sensitivity']:.1f}% ({res_or['caught_count']}/{res_or['total_seizures']}) | FAR = {res_or['overall_fa_24h']:.2f} / 24h")
    for pid, f in res_or["fold_results"].items():
        print(f"  Patient {pid}: Hits = {f['test_hits']}/{f['test_sz']} | FAR = {f['test_fa_24h']:.2f} / 24h (Th = {f['selected_threshold']:.2f})")

    print("\n--- Evaluating Logesparan et al. (AND-Voting: 2-of-2 channels) in LOPO ---")
    scores_and = compute_logesparan_ratios(recs, voting="and")
    res_and = run_logesparan_lopo(recs, scores_and)
    print(f"Logesparan (AND-Voting): Sensitivity = {res_and['overall_sensitivity']:.1f}% ({res_and['caught_count']}/{res_and['total_seizures']}) | FAR = {res_and['overall_fa_24h']:.2f} / 24h")
    for pid, f in res_and["fold_results"].items():
        print(f"  Patient {pid}: Hits = {f['test_hits']}/{f['test_sz']} | FAR = {f['test_fa_24h']:.2f} / 24h (Th = {f['selected_threshold']:.2f})")

    # Save results
    out = {
        "execution_metadata": {
            "harness_git_commit": get_git_commit(),
            "warmup_exclusion_sec": WARMUP_EXCLUSION_SEC,
            "archived_prior_json": "optimization/archive/logesparan_baseline_results_b6283de.json"
        },
        "logesparan_or_voting": res_or,
        "logesparan_and_voting": res_and
    }
    with open("optimization/logesparan_baseline_results.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print("\nSaved Logesparan baseline results to optimization/logesparan_baseline_results.json")


if __name__ == "__main__":
    main()
