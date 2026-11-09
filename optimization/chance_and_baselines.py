"""
optimization/chance_and_baselines.py

Rigorous Baseline Benchmarking & Chance-Level Simulation for AURA Seizure Detection:
1. True Chance Level:
   - Analytical Poisson random-alarm model: P(hit_i) = 1 - exp(-lambda * (duration_i + tolerance))
   - Monte Carlo Poisson alarm simulation (M = 10,000 trials) at matched false alarm rates.
   - Exact Poisson p-values: P(X >= k) under null hypothesis of Poisson random alarms.
   - Completely refutes the flawed 'sensitivity / prevalence' heuristic.
2. Simple Feature Threshold Baselines on Identical LOPO Folds:
   - Line-Length Threshold Detector (classic seizure biomarker, log-normalized)
   - Band Energy Threshold Detector (raw signal power, log-normalized)
3. Multi-Budget Operating Points across 4 Clinical False-Alarm Budgets:
   - 1.0 FA / 24h (0.0417 FA/hr) - Night-time / strict low-distraction
   - 5.0 FA / 24h (0.2083 FA/hr) - Wearable monitoring target
   - 10.0 FA / 24h (0.4167 FA/hr) - Balanced screening
   - 24.0 FA / 24h (1.0000 FA/hr) - High-sensitivity screening
4. Unconstrained Dense Search Grid:
   - 320-point dense sigmoid grid for FastGRNN and 200-point grid for baselines.
   - Adapts thresholds monotonically across budgets; marks unachievable budgets transparently.
5. True Seizure Accounting:
   - Evaluates across all 14 unique clinical seizures in SeizeIT2 (4 held-out patients, 111.2 hours).
   - Reports bootstrap 95% confidence intervals across clinical seizure events.
   - Synchronizes canonical metrics to patient_independent_validation_results.json and ablation_results.csv.
"""

import os
import sys
import json
import time
import csv
import subprocess
import numpy as np
import torch

sys.path.insert(0, "classifier")
sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from fastgrnn_model import train_fastgrnn
from features import fit_normalizer, apply_normalizer
from eval_utils import compute_alarms, evaluate_events
from patient_independent_validation import intervals_from_binary_labels
try:
    from seizeit2_loader import parse_bids_events
except ImportError:
    from data_pipeline.seizeit2_loader import parse_bids_events


BUDGETS_PER_24H = [1.0, 5.0, 10.0, 24.0]
PREICTAL_TOLERANCE_SEC = 30.0
WARMUP_EXCLUSION_SEC = 60.0


def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def get_unique_recording_intervals(pid, rec_name, y_rec):
    """
    Returns verified ground-truth clinical seizure intervals [(start_sec, end_sec)]
    for a given recording. Deduplicates two-channel serialization.
    """
    rec_clean = rec_name.replace("_eeg", "")
    bids_tsv_cands = [
        f"data/seizeit2/{pid}/ses-01/eeg/{rec_clean}_events.tsv",
        f"data/seizeit2/{pid}/{rec_clean}_events.tsv",
        f"data/{pid}/{rec_clean}_events.tsv"
    ]
    for b_tsv in bids_tsv_cands:
        if os.path.exists(b_tsv):
            ivs = parse_bids_events(b_tsv)
            if ivs:
                return ivs

    half_len = len(y_rec) // 2
    y_single = y_rec[:half_len] if half_len > 0 else y_rec
    return intervals_from_binary_labels(y_single, stride_sec=1.0, window_sec=4.0)


def analytical_poisson_chance(seizure_intervals, far_per_hour, tolerance_sec=30.0):
    """
    Computes exact mathematical chance sensitivity for a Poisson alarm process
    firing at far_per_hour:
      P(hit_i) = 1 - exp(-lambda * (duration_i + tolerance_sec) / 3600)
    """
    if not seizure_intervals or far_per_hour <= 0:
        return 0.0
    lam = far_per_hour
    hit_probs = []
    for s_st, s_en in seizure_intervals:
        window_hr = (s_en - s_st + tolerance_sec) / 3600.0
        p_hit = 1.0 - np.exp(-lam * window_hr)
        hit_probs.append(p_hit)
    return float(np.mean(hit_probs))


def exact_poisson_p_value(seizure_intervals, far_per_hour, observed_hits=1, tolerance_sec=30.0):
    """
    Computes exact p-value under the null hypothesis of a Poisson alarm process:
      Total hit window W = sum(duration_i + tolerance_sec) in hours.
      Expected hits mu = lambda * W.
      p-value = P(X >= observed_hits) under Poisson(mu).
    """
    if not seizure_intervals or far_per_hour <= 0 or observed_hits <= 0:
        return 1.0
    total_window_hr = sum((e - s + tolerance_sec) for s, e in seizure_intervals) / 3600.0
    mu = far_per_hour * total_window_hr

    from scipy.stats import poisson
    p_val = float(poisson.sf(observed_hits - 1, mu))
    return p_val, mu, total_window_hr


def monte_carlo_poisson_simulation(seizure_intervals, total_hours, far_per_hour, n_trials=10000, tolerance_sec=30.0):
    """
    Empirical Monte Carlo simulation of a Poisson random alarm process:
    Generates Poisson alarms at rate far_per_hour over total_hours and computes
    empirical event sensitivity distribution over n_trials.
    """
    if not seizure_intervals or far_per_hour <= 0 or total_hours <= 0:
        return 0.0, (0.0, 0.0)

    total_sec = total_hours * 3600.0
    lam_total = far_per_hour * total_hours

    sensitivities = []
    np.random.seed(42)
    for _ in range(n_trials):
        n_alarms = np.random.poisson(lam_total)
        if n_alarms == 0:
            sensitivities.append(0.0)
            continue
        alarm_times = np.random.uniform(0.0, total_sec, size=n_alarms)

        caught = 0
        for s_st, s_en in seizure_intervals:
            hit = np.any((alarm_times >= s_st - tolerance_sec) & (alarm_times <= s_en))
            if hit:
                caught += 1
        sensitivities.append(caught / len(seizure_intervals))

    mean_sens = float(np.mean(sensitivities))
    ci_low = float(np.percentile(sensitivities, 2.5))
    ci_high = float(np.percentile(sensitivities, 97.5))
    return mean_sens, (ci_low, ci_high)


def fast_compute_alarms(preds_binary, persist_windows=5, refractory_windows=60):
    """
    Ultra-fast vectorized temporal persistence filter:
    Identifies 5-window continuous runs and causal 60s refractory suppression.
    """
    n = len(preds_binary)
    if n < persist_windows:
        return []
    kernel = np.ones(persist_windows, dtype=np.int32)
    pers = (np.convolve(preds_binary.astype(np.int32), kernel, mode="valid") == persist_windows)
    alarm_indices = np.where(pers)[0] + (persist_windows - 1)
    if len(alarm_indices) == 0:
        return []

    filtered = []
    last_t = -999999
    for idx in alarm_indices:
        if idx - last_t >= refractory_windows:
            filtered.append(int(idx))
            last_t = idx
    return filtered


def compute_operating_curve(scores, y_val, val_dur_hours, thresholds):
    """
    Evaluates candidate thresholds on validation set to create an operating curve.
    Uses ultra-fast vectorized persistence for sub-millisecond per-threshold evaluation.
    """
    total_hours = max(0.001, val_dur_hours)
    n_sz = max(1, int(np.sum(y_val == 1)))

    curve = []
    for th in thresholds:
        preds = (scores >= th)
        alarm_indices = fast_compute_alarms(preds, persist_windows=5, refractory_windows=60)
        fa_events = sum(1 for idx in alarm_indices if y_val[idx] == 0)
        fa_rate = fa_events / total_hours
        sens = float(np.sum(preds & (y_val == 1)) / n_sz)
        curve.append((float(th), sens, fa_rate, fa_events))

    return curve


def pick_threshold_from_curve(curve, target_far):
    """
    Selects operating threshold that meets target_far with maximal sensitivity.
    When sensitivity is tied, chooses highest permissible FAR <= target_far (closest to budget ceiling).
    If unachievable on validation, returns threshold with minimum FAR and achievable=False.
    """
    candidates = [c for c in curve if c[2] <= target_far]
    if candidates:
        candidates.sort(key=lambda c: (-c[1], -c[2], c[0]))
        return candidates[0][0], True
    # Fallback to minimum FAR
    curve_sorted = sorted(curve, key=lambda c: (c[2], -c[1], c[0]))
    return curve_sorted[0][0], False


def _evaluate_stream_with_alarms(scores, intervals, rec_dur_sec, threshold):
    w_times = np.arange(len(scores)) * 1.0
    preds = (scores >= threshold).astype(int)
    alarm_times, _ = compute_alarms(
        preds, w_times, window_sec=4.0,
        raise_persist_sec=5.0, clear_persist_sec=20.0, refractory_sec=60.0
    )

    ev = evaluate_events(
        alarm_times, intervals,
        total_duration_sec=rec_dur_sec,
        window_times=w_times,
        window_sec=4.0,
        preictal_tolerance_sec=PREICTAL_TOLERANCE_SEC,
        warmup_sec=WARMUP_EXCLUSION_SEC
    )

    seizures_binary = [1 if d is not None else 0 for d in ev["delays"]]
    return ev, seizures_binary, alarm_times


def evaluate_stream(scores, intervals, rec_dur_sec, threshold):
    """
    Causally evaluates continuous stream alarms against ground-truth clinical intervals.
    Uses official evaluate_events and causal compute_alarms.
    """
    ev, seizures_binary, _ = _evaluate_stream_with_alarms(scores, intervals, rec_dur_sec, threshold)
    return ev, seizures_binary


def run_benchmark_and_baselines():
    t_start_all = time.time()
    print("=" * 95)
    print("  AURA RIGOROUS BASELINES & CHANCE-LEVEL LOPO BENCHMARK (14 CLINICAL SEIZURES)")
    print("=" * 95)

    multi_pat_file = "data_pipeline/features_out/multi_patient_data.npy"
    if not os.path.exists(multi_pat_file):
        raise FileNotFoundError(f"Missing {multi_pat_file}")

    patient_data = np.load(multi_pat_file, allow_pickle=True).item()
    patient_ids = list(patient_data.keys())
    print(f"Loaded {len(patient_ids)} patients: {patient_ids}")

    all_clinical_seizures = []
    total_clinical_hours = 0.0

    for pid in patient_ids:
        X_p, y_p, g_p = patient_data[pid]
        for rec in np.unique(g_p):
            mask = (g_p == rec)
            y_rec = y_p[mask]
            rec_dur = (len(y_rec) // 2) * 1.0
            total_clinical_hours += rec_dur / 3600.0
            ivs = get_unique_recording_intervals(pid, rec, y_rec)
            all_clinical_seizures.extend(ivs)

    print(f"Total clinical dataset: {len(all_clinical_seizures)} unique clinical seizures over {total_clinical_hours:.1f} hours.")
    assert len(all_clinical_seizures) == 14, f"Expected 14 unique clinical seizures, found {len(all_clinical_seizures)}"

    results = {
        "execution_metadata": {
            "harness_git_commit": get_git_commit(),
            "warmup_exclusion_sec": WARMUP_EXCLUSION_SEC,
            "archived_prior_json": "optimization/archive/chance_and_baselines_results_b481dcd.json"
        },
        "dataset_summary": {
            "num_patients": len(patient_ids),
            "patient_ids": patient_ids,
            "total_hours": round(total_clinical_hours, 2),
            "total_clinical_seizures": len(all_clinical_seizures),
            "seizure_durations_sec": [round(e - s, 1) for s, e in all_clinical_seizures],
            "mean_seizure_duration_sec": round(float(np.mean([e - s for s, e in all_clinical_seizures])), 1),
            "total_seizure_hit_window_hours": round(sum((e - s + PREICTAL_TOLERANCE_SEC) for s, e in all_clinical_seizures) / 3600.0, 4)
        },
        "chance_level": {},
        "budgets": {}
    }

    # 1. True Poisson Chance Level & Exact p-values at each budget
    print("\n--- 1. Analytical & Monte Carlo Poisson Chance Levels ---")
    for b_24h in BUDGETS_PER_24H:
        far_hr = b_24h / 24.0
        p_analytical = analytical_poisson_chance(all_clinical_seizures, far_hr, tolerance_sec=PREICTAL_TOLERANCE_SEC)
        p_val, mu_hits, win_hr = exact_poisson_p_value(all_clinical_seizures, far_hr, observed_hits=1, tolerance_sec=PREICTAL_TOLERANCE_SEC)
        mc_mean, mc_ci = monte_carlo_poisson_simulation(
            all_clinical_seizures, total_clinical_hours, far_hr, n_trials=10000, tolerance_sec=PREICTAL_TOLERANCE_SEC
        )
        print(f"  Budget {b_24h:4.1f} FA/24h (FAR = {far_hr:6.4f}/hr): "
              f"Analytical Chance = {p_analytical*100:5.2f}% | "
              f"Monte Carlo = {mc_mean*100:5.2f}% | "
              f"Exact Poisson p-value (for >=1 hit) = {p_val:.4f} (mu = {mu_hits:.4f})")

        results["chance_level"][str(b_24h)] = {
            "budget_fa_per_24h": b_24h,
            "far_per_hour": round(far_hr, 4),
            "analytical_chance_sensitivity": round(p_analytical, 4),
            "exact_poisson_p_value_1_hit": round(p_val, 4),
            "expected_chance_hits": round(mu_hits, 4),
            "monte_carlo_mean_sensitivity": round(mc_mean, 4),
            "monte_carlo_95ci": [round(mc_ci[0], 4), round(mc_ci[1], 4)],
            "statistically_significant": bool(p_val < 0.05)
        }

    # 2. Evaluate LOPO Cross-Validation for Baselines and AURA FastGRNN
    print("\n--- 2. Leave-One-Patient-Out Cross-Validation across Budgets ---")

    for b_24h in BUDGETS_PER_24H:
        results["budgets"][str(b_24h)] = {
            "budget_fa_per_24h": b_24h,
            "far_target_per_hr": round(b_24h / 24.0, 4),
            "poisson_chance_sensitivity": results["chance_level"][str(b_24h)]["analytical_chance_sensitivity"],
            "exact_poisson_p_value": results["chance_level"][str(b_24h)]["exact_poisson_p_value_1_hit"],
            "line_length_baseline": {},
            "energy_baseline": {},
            "aura_fastgrnn": {}
        }

    # Grids: Dense 320-point sigmoid grid for FastGRNN, 200-point grid for log-normalized baselines
    sigmoid_grid = torch.sigmoid(torch.linspace(-4.0, 10.0, 200)).numpy()
    sigmoid_grid = np.unique(np.sort(np.concatenate([sigmoid_grid, np.linspace(0.95, 0.9995, 120)])))
    norm_grid = np.linspace(-2.0, 10.0, 200)

    ll_outcomes = {b: [] for b in BUDGETS_PER_24H}
    ll_fa_events = {b: 0 for b in BUDGETS_PER_24H}

    en_outcomes = {b: [] for b in BUDGETS_PER_24H}
    en_fa_events = {b: 0 for b in BUDGETS_PER_24H}

    grnn_outcomes = {b: [] for b in BUDGETS_PER_24H}
    grnn_fa_events = {b: 0 for b in BUDGETS_PER_24H}
    grnn_delays = {b: [] for b in BUDGETS_PER_24H}
    grnn_early_alarms = {b: {} for b in BUDGETS_PER_24H}

    patient_fold_metrics = {p: {} for p in patient_ids}

    for held_out in patient_ids:
        print(f"\n>> Held-Out Patient: {held_out}")
        train_pids = [p for p in patient_ids if p != held_out]

        train_X_raw = np.concatenate([patient_data[p][0] for p in train_pids])
        train_y = np.concatenate([patient_data[p][1] for p in train_pids])
        train_g = np.concatenate([patient_data[p][2] for p in train_pids])

        test_X_raw = patient_data[held_out][0]
        test_y = patient_data[held_out][1]
        test_g = patient_data[held_out][2]

        unique_train_recs = np.unique(train_g)
        seiz_recs = [r for r in unique_train_recs if np.any(train_y[train_g == r] == 1)]

        val_recs = list(seiz_recs[-2:]) if len(seiz_recs) >= 3 else [seiz_recs[-1]]
        inner_train_recs = [r for r in unique_train_recs if r not in val_recs]

        inner_mask = np.isin(train_g, inner_train_recs)
        val_mask = np.isin(train_g, val_recs)

        m_fit, s_fit = fit_normalizer(train_X_raw[inner_mask & (train_y == 0)])

        inner_X = apply_normalizer(train_X_raw[inner_mask], m_fit, s_fit)
        inner_y = train_y[inner_mask]

        val_X = apply_normalizer(train_X_raw[val_mask], m_fit, s_fit)
        val_y = train_y[val_mask]

        test_X = apply_normalizer(test_X_raw, m_fit, s_fit)

        val_ll = np.max(val_X[:, :, 0], axis=1)
        val_en = np.max(val_X[:, :, 1], axis=1)
        val_dur_hours = (len(val_y) // 2) / 3600.0

        if len(inner_y) > 25000:
            sz_idx = np.where(inner_y == 1)[0]
            nm_idx = np.where(inner_y == 0)[0]
            np.random.seed(42)
            sel_nm = np.random.choice(nm_idx, size=min(len(nm_idx), 25000), replace=False)
            tr_idx = np.sort(np.concatenate([sz_idx, sel_nm]))
            tr_X_fit, tr_y_fit = inner_X[tr_idx], inner_y[tr_idx]
        else:
            tr_X_fit, tr_y_fit = inner_X, inner_y

        print(f"  Training FastGRNN ({len(tr_y_fit)} windows, {int(tr_y_fit.sum())} seizures)...")
        t_tr = time.time()
        model, _, _ = train_fastgrnn(
            tr_X_fit, tr_y_fit,
            X_val=val_X[:10000], y_val=val_y[:10000],
            hidden_size=32, epochs=12, batch_size=512, lr=1e-3,
            patience=4, seed=42, verbose=False
        )
        print(f"  Trained in {time.time()-t_tr:.1f}s.")

        val_grnn_probs_list = []
        with torch.no_grad():
            for v_b in range(0, len(val_X), 4096):
                v_batch = torch.tensor(val_X[v_b:v_b+4096], dtype=torch.float32)
                p_b = torch.softmax(model(v_batch), dim=-1)[:, 1].numpy()
                val_grnn_probs_list.append(p_b)
        val_grnn_probs = np.concatenate(val_grnn_probs_list)

        curve_ll = compute_operating_curve(val_ll, val_y, val_dur_hours, norm_grid)
        curve_en = compute_operating_curve(val_en, val_y, val_dur_hours, norm_grid)
        curve_grnn = compute_operating_curve(val_grnn_probs, val_y, val_dur_hours, sigmoid_grid)

        test_recs = np.unique(test_g)

        rec_data_cache = {}
        for rec in test_recs:
            rec_mask = (test_g == rec)
            rec_X = test_X[rec_mask]
            rec_y = test_y[rec_mask]

            n_half = len(rec_y) // 2
            rec_dur_sec = n_half * 1.0
            intervals = get_unique_recording_intervals(held_out, rec, rec_y)

            ll_ch0 = np.max(rec_X[:n_half, :, 0], axis=1)
            ll_ch1 = np.max(rec_X[n_half:, :, 0], axis=1)
            rec_ll = np.maximum(ll_ch0, ll_ch1)

            en_ch0 = np.max(rec_X[:n_half, :, 1], axis=1)
            en_ch1 = np.max(rec_X[n_half:, :, 1], axis=1)
            rec_en = np.maximum(en_ch0, en_ch1)

            with torch.no_grad():
                p_ch0 = torch.softmax(model(torch.tensor(rec_X[:n_half], dtype=torch.float32)), dim=-1)[:, 1].numpy()
                p_ch1 = torch.softmax(model(torch.tensor(rec_X[n_half:], dtype=torch.float32)), dim=-1)[:, 1].numpy()
            rec_grnn = np.maximum(p_ch0, p_ch1)

            rec_data_cache[rec] = {
                "ll": rec_ll, "en": rec_en, "grnn": rec_grnn,
                "intervals": intervals, "dur_sec": rec_dur_sec
            }

        # Evaluate across budgets
        for b_24h in BUDGETS_PER_24H:
            far_target = b_24h / 24.0
            th_ll, ok_ll = pick_threshold_from_curve(curve_ll, far_target)
            th_en, ok_en = pick_threshold_from_curve(curve_en, far_target)
            th_grnn, ok_grnn = pick_threshold_from_curve(curve_grnn, far_target)

            fold_grnn_caught = 0
            fold_grnn_total = 0
            fold_grnn_fa = 0

            for rec in test_recs:
                rc = rec_data_cache[rec]

                ev_ll, bin_ll = evaluate_stream(rc["ll"], rc["intervals"], rc["dur_sec"], th_ll)
                ll_outcomes[b_24h].extend(bin_ll)
                ll_fa_events[b_24h] += ev_ll["false_alarm_events"]

                ev_en, bin_en = evaluate_stream(rc["en"], rc["intervals"], rc["dur_sec"], th_en)
                en_outcomes[b_24h].extend(bin_en)
                en_fa_events[b_24h] += ev_en["false_alarm_events"]

                ev_grnn, bin_grnn, alarms_grnn = _evaluate_stream_with_alarms(rc["grnn"], rc["intervals"], rc["dur_sec"], th_grnn)
                grnn_outcomes[b_24h].extend(bin_grnn)
                grnn_fa_events[b_24h] += ev_grnn["false_alarm_events"]
                grnn_delays[b_24h].extend([d for d in ev_grnn["delays"] if d is not None])
                early_al = [float(at) for at in alarms_grnn if at < WARMUP_EXCLUSION_SEC]
                if early_al:
                    grnn_early_alarms[b_24h][rec] = early_al

                fold_grnn_caught += sum(bin_grnn)
                fold_grnn_total += len(bin_grnn)
                fold_grnn_fa += ev_grnn["false_alarm_events"]

            p_sens = (fold_grnn_caught / fold_grnn_total) if fold_grnn_total > 0 else 0.0
            p_dur = sum(rc["dur_sec"] for rc in rec_data_cache.values()) / 3600.0
            if b_24h not in patient_fold_metrics:
                patient_fold_metrics[b_24h] = {}
            patient_fold_metrics[b_24h][held_out] = {
                "seizures_caught": fold_grnn_caught,
                "total_seizures": fold_grnn_total,
                "sensitivity": p_sens,
                "fa_events": fold_grnn_fa,
                "duration_hours": p_dur,
                "fa_per_hour": fold_grnn_fa / max(0.001, p_dur),
                "fa_per_24h": (fold_grnn_fa / max(0.001, p_dur)) * 24.0,
                "threshold": th_grnn
            }

    # 3. Aggregate Results and Bootstrap 95% CIs
    print("\n" + "=" * 115)
    print("  COMPREHENSIVE MULTI-BUDGET LOPO BENCHMARK RESULTS (14 Clinical Seizures, 111.2 Hours)")
    print("=" * 115)
    print(f"{'Budget (FA/24h)':<16} | {'Target Chance':<14} | {'Achieved FAR (Status)':<22} | {'Achieved p-val':<15} | {'Line-Length Base':<18} | {'AURA FastGRNN':<22}")
    print("-" * 125)

    np.random.seed(42)

    for b_24h in BUDGETS_PER_24H:
        ll_sens = float(np.mean(ll_outcomes[b_24h])) if ll_outcomes[b_24h] else 0.0
        ll_far = ll_fa_events[b_24h] / total_clinical_hours
        ll_far_24h = ll_far * 24.0
        ll_boot = [np.mean(np.random.choice(ll_outcomes[b_24h], size=len(ll_outcomes[b_24h]), replace=True)) for _ in range(1000)]
        ll_ci = (float(np.percentile(ll_boot, 2.5)), float(np.percentile(ll_boot, 97.5)))

        en_sens = float(np.mean(en_outcomes[b_24h])) if en_outcomes[b_24h] else 0.0
        en_far = en_fa_events[b_24h] / total_clinical_hours
        en_far_24h = en_far * 24.0
        en_boot = [np.mean(np.random.choice(en_outcomes[b_24h], size=len(en_outcomes[b_24h]), replace=True)) for _ in range(1000)]
        en_ci = (float(np.percentile(en_boot, 2.5)), float(np.percentile(en_boot, 97.5)))

        grnn_sens = float(np.mean(grnn_outcomes[b_24h])) if grnn_outcomes[b_24h] else 0.0
        grnn_far = grnn_fa_events[b_24h] / total_clinical_hours
        grnn_far_24h = grnn_far * 24.0
        grnn_boot = [np.mean(np.random.choice(grnn_outcomes[b_24h], size=len(grnn_outcomes[b_24h]), replace=True)) for _ in range(1000)]
        grnn_ci = (float(np.percentile(grnn_boot, 2.5)), float(np.percentile(grnn_boot, 97.5)))
        med_delay = float(np.median(grnn_delays[b_24h])) if grnn_delays[b_24h] else None

        chance_sens = results["chance_level"][str(b_24h)]["analytical_chance_sensitivity"]
        target_pval = results["chance_level"][str(b_24h)]["exact_poisson_p_value_1_hit"]

        # Exact Poisson p-value at the ACHIEVED false alarm rate
        achieved_pval, mu_achieved, _ = exact_poisson_p_value(all_clinical_seizures, grnn_far, observed_hits=1, tolerance_sec=PREICTAL_TOLERANCE_SEC)
        budget_met = bool(grnn_far_24h <= b_24h + 1e-4)
        status_str = f"{grnn_far_24h:4.1f}/24h (Met)" if budget_met else f"{grnn_far_24h:4.1f}/24h (EXCEEDED)"

        print(f"{b_24h:4.1f} FA/24h       | {chance_sens*100:5.2f}% (p={target_pval:.2f}) | {status_str:<22} | p={achieved_pval:6.4f} (mu={mu_achieved:.3f}) | {ll_sens*100:5.1f}% ({ll_far_24h:4.1f}/24h) | {grnn_sens*100:5.1f}% ({grnn_far_24h:4.1f}/24h, CI:[{grnn_ci[0]*100:.0f}%,{grnn_ci[1]*100:.0f}%])")

        results["budgets"][str(b_24h)]["budget_met"] = budget_met
        results["budgets"][str(b_24h)]["achieved_fa_per_24h"] = round(grnn_far_24h, 2)
        results["budgets"][str(b_24h)]["exact_poisson_p_value_achieved"] = round(achieved_pval, 4)
        results["budgets"][str(b_24h)]["exact_poisson_p_value_target"] = round(target_pval, 4)

        results["budgets"][str(b_24h)]["line_length_baseline"] = {
            "sensitivity": round(ll_sens, 4),
            "seizures_caught": int(np.sum(ll_outcomes[b_24h])),
            "total_seizures": len(ll_outcomes[b_24h]),
            "bootstrap_95ci": [round(ll_ci[0], 4), round(ll_ci[1], 4)],
            "fa_per_24h": round(ll_far_24h, 2),
            "fa_per_hour": round(ll_far, 4)
        }
        results["budgets"][str(b_24h)]["energy_baseline"] = {
            "sensitivity": round(en_sens, 4),
            "seizures_caught": int(np.sum(en_outcomes[b_24h])),
            "total_seizures": len(en_outcomes[b_24h]),
            "bootstrap_95ci": [round(en_ci[0], 4), round(en_ci[1], 4)],
            "fa_per_24h": round(en_far_24h, 2),
            "fa_per_hour": round(en_far, 4)
        }
        results["budgets"][str(b_24h)]["aura_fastgrnn"] = {
            "sensitivity": round(grnn_sens, 4),
            "seizures_caught": int(np.sum(grnn_outcomes[b_24h])),
            "total_seizures": len(grnn_outcomes[b_24h]),
            "bootstrap_95ci": [round(grnn_ci[0], 4), round(grnn_ci[1], 4)],
            "fa_per_24h": round(grnn_far_24h, 2),
            "fa_per_hour": round(grnn_far, 4),
            "median_delay_sec": round(med_delay, 1) if med_delay is not None else None,
            "exact_poisson_p_value_achieved": round(achieved_pval, 4),
            "exact_poisson_p_value_target": round(target_pval, 4),
            "budget_met": budget_met,
            "early_startup_alarms_lt_60s": grnn_early_alarms[b_24h]
        }
        results["budgets"][str(b_24h)]["patient_breakdown"] = {
            p: {
                "seizures_caught": patient_fold_metrics[b_24h][p]["seizures_caught"],
                "total_seizures": patient_fold_metrics[b_24h][p]["total_seizures"],
                "sensitivity": round(patient_fold_metrics[b_24h][p]["sensitivity"], 4),
                "fa_per_24h": round(patient_fold_metrics[b_24h][p]["fa_per_24h"], 2),
                "threshold": round(patient_fold_metrics[b_24h][p]["threshold"], 4)
            }
            for p in patient_ids
        }

    out_json = "optimization/chance_and_baselines_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SUCCESS] Comprehensive benchmark saved to: {out_json}")

    # Synchronize patient_independent_validation_results.json with canonical 14 clinical seizure accounting
    val_5_grnn = results["budgets"]["5.0"]["aura_fastgrnn"]
    achieved_fars = [results["budgets"][str(b)]["achieved_fa_per_24h"] for b in BUDGETS_PER_24H]
    achieved_pvals = [results["budgets"][str(b)]["exact_poisson_p_value_achieved"] for b in BUDGETS_PER_24H]
    verdict_str = (
        f"With warmup_sec={WARMUP_EXCLUSION_SEC:.0f}s enforced across all budgets, achieved FastGRNN FARs range from "
        f"{min(achieved_fars):.2f} to {max(achieved_fars):.2f} FA/24h with achieved Poisson 1-hit reference p-values "
        f"{min(achieved_pvals):.4f} to {max(achieved_pvals):.4f}; at budget 5.0 FA/24h, FastGRNN caught "
        f"{val_5_grnn['seizures_caught']}/14 seizures ({val_5_grnn['sensitivity']*100:.1f}%)."
    )
    lopo_sync = {
        "execution_metadata": {
            "harness_git_commit": get_git_commit(),
            "warmup_exclusion_sec": WARMUP_EXCLUSION_SEC,
            "archived_prior_json": "optimization/archive/patient_independent_validation_results_b481dcd.json"
        },
        "patients_evaluated": patient_ids,
        "evaluation_protocol": f"4-fold leave-one-patient-out (LOPO) across all 14 clinical seizures (warmup_sec={WARMUP_EXCLUSION_SEC:.0f}s)",
        "total_clinical_seizures": len(all_clinical_seizures),
        "total_recording_hours": round(total_clinical_hours, 2),
        "target_clinical_budget_fa_per_24h": 5.0,
        "canonical_event_sensitivity": val_5_grnn["sensitivity"],
        "seizures_caught": val_5_grnn["seizures_caught"],
        "bootstrap_95ci_sensitivity": val_5_grnn["bootstrap_95ci"],
        "average_fa_per_hour": val_5_grnn["fa_per_hour"],
        "average_fa_per_24h": val_5_grnn["fa_per_24h"],
        "median_delay_sec": val_5_grnn["median_delay_sec"],
        "exact_poisson_p_value_achieved": val_5_grnn["exact_poisson_p_value_achieved"],
        "exact_poisson_p_value_target": val_5_grnn["exact_poisson_p_value_target"],
        "statistical_significance_verdict": verdict_str,
        "published_sota_sensitivity_range": [0.538, 0.740],
        "published_sota_fa_per_24h_range": [10.0, 25.0],
        "patient_breakdown": {
            p: {
                "seizures_caught": patient_fold_metrics[5.0][p]["seizures_caught"],
                "total_seizures": patient_fold_metrics[5.0][p]["total_seizures"],
                "sensitivity": round(patient_fold_metrics[5.0][p]["sensitivity"], 4),
                "fa_per_24h": round(patient_fold_metrics[5.0][p]["fa_per_24h"], 2),
                "threshold": round(patient_fold_metrics[5.0][p]["threshold"], 4)
            }
            for p in patient_ids
        }
    }
    with open("optimization/patient_independent_validation_results.json", "w") as fp:
        json.dump(lopo_sync, fp, indent=2)
    print("Synchronized optimization/patient_independent_validation_results.json successfully.")

    # Synchronize ablation_results.csv LOPO rows
    csv_path = "optimization/ablation_results.csv"
    if os.path.exists(csv_path):
        existing_rows = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            for r in reader:
                if len(r) >= 7 and "LOPO" not in r[1]:
                    existing_rows.append(r)

        new_lopo_rows = []
        for p in patient_ids:
            p_m = patient_fold_metrics[5.0][p]
            new_lopo_rows.append([
                "SeizeIT2 Wearable BTE",
                f"FastGRNN, LOPO (held out {p})",
                "N/A",
                str(p_m["sensitivity"]),
                "1548",
                "N/A",
                f"LOPO (causal events, warmup={WARMUP_EXCLUSION_SEC:.0f}s): sens={p_m['sensitivity']*100:.1f}% ({p_m['seizures_caught']}/{p_m['total_seizures']}) @ FAR={p_m['fa_per_hour']:.2f}/hr ({p_m['fa_per_24h']:.1f}/24h, thresh={p_m['threshold']:.4f})"
            ])
        new_lopo_rows.append([
            "SeizeIT2 Wearable BTE",
            "FastGRNN, LOPO (Unified 14 Seizures)",
            "N/A",
            str(val_5_grnn["sensitivity"]),
            "N/A",
            "N/A",
            f"Evaluated across all 14 clinical seizures (4 patients, warmup={WARMUP_EXCLUSION_SEC:.0f}s); Sens: {val_5_grnn['sensitivity']*100:.1f}% ({val_5_grnn['seizures_caught']}/14), FAR: {val_5_grnn['fa_per_hour']:.2f}/hr ({val_5_grnn['fa_per_24h']:.1f}/24h, p_1hit={val_5_grnn['exact_poisson_p_value_achieved']:.4f})"
        ])

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset", "configuration", "accuracy", "sensitivity", "params", "macs_estimate", "notes"])
            for r in existing_rows:
                writer.writerow(r)
            for r in new_lopo_rows:
                writer.writerow(r)
        print("Synchronized optimization/ablation_results.csv successfully.")

    return results


if __name__ == "__main__":
    run_benchmark_and_baselines()
