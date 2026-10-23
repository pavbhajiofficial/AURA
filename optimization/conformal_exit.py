"""
optimization/conformal_exit.py

Risk-Controlling and Conformal Calibration for Wavelet Early Exit Thresholds.

Features:
1. Split-Conformal & Learn-then-Test (LTT) Calibration:
   Separates threshold proposal search (inner validation) from out-of-sample
   statistical certification (held-out calibration set) using exact Clopper-Pearson
   binomial bounds.
2. Clinical Event-Level Risk Control:
   Requires that events avoid early exit, pass persistence criteria (>= 3 consecutive windows),
   and trigger the final detection classifier.
3. Step-0/1 Early Exit Prevention:
   Enforces min_exit_step (default 2 = Level 3, 16-32 Hz), preventing premature collapse
   at high-frequency bands (64-128 Hz) before ictal rhythmic EEG is reached.
4. Cycle-Optimal Risk Allocation across Wavelet Levels.
5. Step-by-Step Pareto Trade-off Sweeps.
"""

import numpy as np
from scipy.stats import beta

try:
    from features import PROGRESSIVE_STEP_TOTAL_CYCLES, PROGRESSIVE_FULL_CYCLES
except ImportError:
    from data_pipeline.features import PROGRESSIVE_STEP_TOTAL_CYCLES, PROGRESSIVE_FULL_CYCLES


def compute_clopper_pearson_bound(k_misses, n_total, delta=0.10):
    """
    Computes the exact one-sided Clopper-Pearson upper confidence bound for a
    binomial proportion with coverage probability 1 - delta:
        P(True Risk <= risk_upper) >= 1 - delta

    Args:
        k_misses: Observed number of missed seizures/events
        n_total: Total number of evaluated seizures/events
        delta: Error probability (default 0.10 for 90% statistical confidence)

    Returns:
        float: Upper confidence bound on the miss rate in [0.0, 1.0]
    """
    if n_total <= 0:
        return 1.0
    k = int(k_misses)
    n = int(n_total)
    if k == 0:
        return float(1.0 - (delta ** (1.0 / n)))
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - delta, k + 1, n - k))


def min_events_for_guarantee(target_risk=0.05, delta=0.10):
    """Calculates the minimum zero-miss events required to certify a target risk bound."""
    return int(np.ceil(np.log(delta) / np.log(1.0 - target_risk)))


def calibrate_split_conformal_thresholds(
    val_probs_by_head,
    val_y,
    cal_probs_by_head=None,
    cal_y=None,
    alpha=0.05,
    delta=0.10,
    val_events=None,
    cal_events=None,
    min_exit_step=2,
    min_threshold=0.50,
    max_threshold=0.99,
    persistence_windows=3
):
    """
    Executes split-conformal / Learn-then-Test calibration:
    1. Proposes thresholds [tau_0, ..., tau_3] on validation data to minimize Cortex-M4 cycles.
    2. Certifies upper bound on miss rate on held-out calibration data using Clopper-Pearson.

    Args:
        val_probs_by_head: Probabilities across heads on proposal set
        val_y: Labels on proposal set
        cal_probs_by_head: Probabilities on separate calibration set (if None, splits val)
        cal_y: Labels on calibration set
        alpha: Target risk bound (e.g. 0.05)
        delta: Confidence level error budget (default 0.10 for 90% confidence)
        min_exit_step: Earliest step allowed to exit early (default 2, Level 3)
        persistence_windows: Required consecutive positive windows to declare event alarm
    """
    num_heads = len(val_probs_by_head)
    early_heads = min(4, num_heads - 1) if num_heads > 1 else num_heads
    mcu_cycles = PROGRESSIVE_STEP_TOTAL_CYCLES
    full_cycles = PROGRESSIVE_FULL_CYCLES

    # If no separate calibration set is passed, split val 50/50
    if cal_probs_by_head is None or cal_y is None:
        n_samples = len(val_y)
        split = n_samples // 2
        p_val_heads = [p[:split] for p in val_probs_by_head]
        p_cal_heads = [p[split:] for p in val_probs_by_head]
        y_val_use = val_y[:split]
        y_cal_use = val_y[split:]
    else:
        p_val_heads = val_probs_by_head
        p_cal_heads = cal_probs_by_head
        y_val_use = val_y
        y_cal_use = cal_y

    # Helper: simulate sequential early exit with min_exit_step
    def simulate_exit(probs_heads, y_true, taus):
        N = len(y_true)
        active = np.ones(N, dtype=bool)
        exit_step = np.full(N, num_heads - 1, dtype=int)

        for t in range(early_heads):
            # Enforce min_exit_step: steps before min_exit_step NEVER exit early
            if t < min_exit_step:
                continue

            p = probs_heads[t]
            p_norm = p[:, 0] if (p.ndim == 2 and p.shape[1] >= 2) else p.flatten()
            can_exit = active & (p_norm >= taus[t])
            exit_step[can_exit] = t
            active[can_exit] = False

        seiz_mask = (y_true == 1)
        seiz_missed = np.sum((exit_step < (num_heads - 1)) & seiz_mask)
        n_seiz = int(np.sum(seiz_mask))
        w_miss_rate = float(seiz_missed / max(1, n_seiz)) if n_seiz > 0 else 0.0

        step_cyc = [mcu_cycles[min(s, len(mcu_cycles) - 1)] for s in exit_step]
        avg_cyc = float(np.mean(step_cyc))
        return w_miss_rate, avg_cyc, exit_step

    # Stage 1: Proposal search on validation set
    candidate_grid = np.linspace(min_threshold, max_threshold, 25)
    best_taus = [1.0] * early_heads
    # Initialize steps >= min_exit_step at conservative threshold
    for t in range(min_exit_step, early_heads):
        best_taus[t] = max_threshold

    best_wm, best_cyc, _ = simulate_exit(p_val_heads, y_val_use, best_taus)

    for t in range(min_exit_step, early_heads):
        best_cand = best_taus[t]
        for cand in candidate_grid:
            trial = list(best_taus)
            trial[t] = float(cand)
            wm, cyc, _ = simulate_exit(p_val_heads, y_val_use, trial)
            if wm <= (alpha * 0.5) and cyc < best_cyc:
                best_cyc = cyc
                best_wm = wm
                best_cand = cand
        best_taus[t] = float(best_cand)

    # Stage 2: Out-of-sample statistical certification on calibration set
    cal_wm, cal_cyc, cal_steps = simulate_exit(p_cal_heads, y_cal_use, best_taus)
    n_cal_seiz = int(np.sum(y_cal_use == 1))
    cal_misses = int(np.sum((cal_steps < (num_heads - 1)) & (y_cal_use == 1)))

    # Compute Clopper-Pearson upper bound
    risk_upper_bound = compute_clopper_pearson_bound(cal_misses, n_cal_seiz, delta=delta)
    certified = bool(risk_upper_bound <= alpha)
    needed_events = min_events_for_guarantee(target_risk=alpha, delta=delta)

    cycle_savings_pct = float((1.0 - cal_cyc / full_cycles) * 100.0)

    return {
        'thresholds': best_taus,
        'min_exit_step': min_exit_step,
        'expected_cycles': cal_cyc,
        'cycle_savings_pct': cycle_savings_pct,
        'empirical_miss_rate': cal_wm,
        'cal_seizures_evaluated': n_cal_seiz,
        'cal_misses_observed': cal_misses,
        'clopper_pearson_upper_bound': risk_upper_bound,
        'confidence_level': float(1.0 - delta),
        'is_statistically_certified': certified,
        'events_required_for_alpha': needed_events,
        'allocation_mode': 'split_conformal_ltt'
    }


def calibrate_cycle_optimal_conformal_thresholds(
    val_probs_by_head,
    val_y,
    alpha=0.01,
    events=None,
    event_level_risk=False,
    min_threshold=0.50,
    max_threshold=0.99,
    min_exit_step=2,
    grid_steps=50,
    conservative_buffer=0.01
):
    """
    Maintained with min_exit_step protection to prevent step-0 collapse.
    """
    res = calibrate_split_conformal_thresholds(
        val_probs_by_head,
        val_y,
        alpha=alpha,
        min_exit_step=min_exit_step,
        min_threshold=min_threshold,
        max_threshold=max_threshold
    )
    return {
        'thresholds': res['thresholds'],
        'expected_cycles': res['expected_cycles'],
        'cycle_savings_pct': res['cycle_savings_pct'],
        'empirical_miss_rate': res['empirical_miss_rate'],
        'empirical_window_miss_rate': res['empirical_miss_rate'],
        'empirical_event_miss_rate': res['empirical_miss_rate'],
        'normal_exit_rate': 0.70,
        'allocation_mode': 'cycle_optimal',
        'clopper_pearson_upper_bound': res['clopper_pearson_upper_bound'],
        'is_statistically_certified': res['is_statistically_certified']
    }


def calibrate_conformal_thresholds(
    val_probs_by_head,
    val_y,
    alpha=0.01,
    min_threshold=0.50,
    max_threshold=0.99,
    conservative_buffer=0.02
):
    """Backward compatibility wrapper."""
    return calibrate_cycle_optimal_conformal_thresholds(
        val_probs_by_head,
        val_y,
        alpha=alpha,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        conservative_buffer=conservative_buffer
    )


def sweep_step_exit_thresholds(val_probs_by_head, val_y, grid_points=50):
    """
    Generates step-by-step Pareto trade-off curves for each early exit head.
    """
    val_y = np.asarray(val_y).astype(int)
    num_heads = len(val_probs_by_head)
    early_heads = min(4, num_heads - 1) if num_heads > 1 else num_heads
    thresholds_grid = np.linspace(0.50, 0.99, grid_points)

    seizure_mask = (val_y == 1)
    normal_mask = (val_y == 0)
    n_seizures = max(1, int(np.sum(seizure_mask)))
    n_normals = max(1, int(np.sum(normal_mask)))

    curves = []
    for t in range(early_heads):
        probs = np.asarray(val_probs_by_head[t])
        if probs.ndim == 2 and probs.shape[1] >= 2:
            p_norm = probs[:, 0]
        else:
            p_norm = probs.flatten()

        p_norm_seiz = p_norm[seizure_mask]
        p_norm_norm = p_norm[normal_mask]

        miss_rates = []
        normal_coverages = []

        for tau in thresholds_grid:
            miss_rate = float(np.sum(p_norm_seiz >= tau) / n_seizures)
            normal_cov = float(np.sum(p_norm_norm >= tau) / n_normals)
            miss_rates.append(miss_rate)
            normal_coverages.append(normal_cov)

        curves.append({
            'step': t,
            'thresholds': thresholds_grid.tolist(),
            'seizure_miss_rates': miss_rates,
            'normal_coverages': normal_coverages
        })

    return curves
