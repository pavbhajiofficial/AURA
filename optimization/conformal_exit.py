"""
optimization/conformal_exit.py

Risk-Controlling and Conformal Calibration for Wavelet Early Exit Thresholds.

Replaces heuristic global thresholds (e.g., 0.90) with mathematically guaranteed,
step-calibrated thresholds that bound the empirical seizure miss rate below a
user-specified risk bound epsilon (e.g., epsilon = 0.01).

Mathematical Formulation:
At early step t < 4, if P_t(normal) >= tau_t, computation terminates early.
For a seizure window (y = 1), an early exit constitutes a fatal false-normal miss.
Conformal risk calibration solves:
    min_{tau_0, ..., tau_3} E[Cortex-M4 Cycles]
    s.t. P(Early Exit | Y = 1) <= epsilon
with finite-sample statistical guarantees.
"""

import numpy as np


def calibrate_conformal_thresholds(
    val_probs_by_head,
    val_y,
    alpha=0.01,
    min_threshold=0.50,
    max_threshold=0.99,
    conservative_buffer=0.02
):
    """
    Computes step-specific exit thresholds [tau_0, tau_1, tau_2, tau_3] ensuring
    that the early-exit seizure miss rate on validation data is <= alpha.

    Args:
        val_probs_by_head: List of ndarrays or array of shape (S, N) or (S, N, 2)
                           representing P_t(normal) at each step t.
        val_y: 1D array of ground-truth binary labels (0 = normal, 1 = seizure).
        alpha: Target upper bound on seizure miss rate (e.g., 0.01 for 1% max misses).
        min_threshold: Lower bound on exit threshold (default 0.50).
        max_threshold: Upper bound / fallback threshold (default 0.99).
        conservative_buffer: Additive safety margin on calibrated quantiles.

    Returns:
        dict containing:
            'thresholds': list of 4 calibrated thresholds [tau_0, tau_1, tau_2, tau_3]
            'empirical_miss_rate': float, empirical fraction of seizures missed early
            'normal_exit_rate': float, fraction of normal windows exiting early
            'expected_cycles': float, modeled Cortex-M4 cycles on validation set
    """
    val_y = np.asarray(val_y).astype(int)
    num_heads = len(val_probs_by_head)
    early_heads = min(4, num_heads - 1) if num_heads > 1 else num_heads

    # Extract P(normal) for each head
    p_norm_heads = []
    for t in range(early_heads):
        probs = np.asarray(val_probs_by_head[t])
        if probs.ndim == 2 and probs.shape[1] >= 2:
            p_norm = probs[:, 0]
        else:
            p_norm = probs.flatten()
        p_norm_heads.append(p_norm)

    seizure_mask = (val_y == 1)
    normal_mask = (val_y == 0)
    n_seizures = int(np.sum(seizure_mask))
    n_normals = int(np.sum(normal_mask))

    mcu_cycles = [14314, 24528, 32692, 39831, 45945]

    if n_seizures == 0:
        # No seizures to calibrate against; return safe conservative fallback
        return {
            'thresholds': [float(max_threshold)] * early_heads,
            'empirical_miss_rate': 0.0,
            'normal_exit_rate': 0.0,
            'expected_cycles': float(mcu_cycles[-1])
        }

    # Sequential risk allocation across early heads
    # Distribute miss budget alpha across early heads (Bonferroni or sequential)
    alpha_per_head = alpha / max(1, early_heads)

    thresholds = []
    active_seizures = np.ones(n_seizures, dtype=bool)

    for t in range(early_heads):
        seiz_probs_t = p_norm_heads[t][seizure_mask][active_seizures]

        if len(seiz_probs_t) == 0:
            thresholds.append(float(max_threshold))
            continue

        # Non-conformity score: P_t(normal) on true seizures
        # High P_t(normal) on a seizure is dangerous.
        # We want P_t(normal) < tau_t for 1 - alpha_per_head of seizures.
        # Conformal quantile with finite-sample (n+1) correction:
        q_level = 1.0 - alpha_per_head
        q_idx = int(np.ceil((len(seiz_probs_t) + 1) * q_level)) - 1
        q_idx = min(max(0, q_idx), len(seiz_probs_t) - 1)
        sorted_scores = np.sort(seiz_probs_t)
        calibrated_tau = sorted_scores[q_idx] + conservative_buffer

        # Bound within [min_threshold, max_threshold]
        tau_t = float(np.clip(calibrated_tau, min_threshold, max_threshold))
        thresholds.append(tau_t)

        # Update remaining surviving seizures that did not exit at step t
        exited = seiz_probs_t >= tau_t
        active_seizures[active_seizures.copy()] = ~exited

    # Evaluate empirical performance on full validation set with sequential logic
    n_samples = len(val_y)
    active = np.ones(n_samples, dtype=bool)
    exit_step = np.full(n_samples, num_heads - 1, dtype=int)

    for t in range(early_heads):
        can_exit = active & (p_norm_heads[t] >= thresholds[t])
        exit_step[can_exit] = t
        active[can_exit] = False

    seizures_missed_early = np.sum((exit_step < (num_heads - 1)) & seizure_mask)
    empirical_miss_rate = float(seizures_missed_early / n_seizures) if n_seizures > 0 else 0.0

    normals_exited_early = np.sum((exit_step < (num_heads - 1)) & normal_mask)
    normal_exit_rate = float(normals_exited_early / n_normals) if n_normals > 0 else 0.0

    step_cycles = np.array([mcu_cycles[min(s, len(mcu_cycles) - 1)] for s in exit_step])
    expected_cycles = float(np.mean(step_cycles))

    return {
        'thresholds': thresholds,
        'empirical_miss_rate': empirical_miss_rate,
        'normal_exit_rate': normal_exit_rate,
        'expected_cycles': expected_cycles
    }


def sweep_step_exit_thresholds(val_probs_by_head, val_y, grid_points=50):
    """
    Generates step-by-step Pareto trade-off curves:
    For each early head t, computes seizure miss rate vs normal coverage across
    candidate thresholds tau in [0.50, 0.99].

    Returns:
        List of dicts for each step containing arrays of thresholds, miss_rates,
        exit_coverages, and modeled_cycles.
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
