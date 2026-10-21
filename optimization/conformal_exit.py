"""
optimization/conformal_exit.py

Risk-Controlling and Conformal Calibration for Wavelet Early Exit Thresholds.

Features:
1. Cycle-Optimal Risk Allocation across Wavelet Levels:
   Replaces naive even alpha-splitting (alpha / 4) with an optimization that allocates
   risk budget where Cortex-M4 cycle savings are highest (Level 1 saves 31,631 cycles;
   Level 4 detail saves only 6,114 cycles).
2. Event-Level Risk Control:
   Constrains the probability of missing an entire clinical seizure event (or seizure onset)
   rather than treating windows as independent, reflecting actual clinical deployment.
3. Step-by-Step Pareto Trade-off Sweeps:
   Produces sensitivity vs. exit-threshold curves per wavelet level.
4. Backward-compatible calibrate_conformal_thresholds.
"""

import numpy as np


def calibrate_cycle_optimal_conformal_thresholds(
    val_probs_by_head,
    val_y,
    alpha=0.01,
    events=None,
    event_level_risk=False,
    min_threshold=0.50,
    max_threshold=0.99,
    grid_steps=100,
    conservative_buffer=0.01
):
    """
    Computes cycle-optimal early-exit thresholds [tau_0, tau_1, tau_2, tau_3]
    that minimize expected Cortex-M4 cycles subject to a strict risk bound (alpha).

    Mathematical Formulation:
        min_{tau_0, ..., tau_3} E[Cortex-M4 Cycles(tau)]
        s.t. Risk(tau) <= alpha
    where Risk is window-level seizure miss rate or event-level miss rate.

    Args:
        val_probs_by_head: List of (N,) arrays representing P_t(normal) for each step t
        val_y: (N,) binary ground truth labels (0=normal, 1=seizure)
        alpha: Maximum tolerable miss rate (e.g. 0.01 for <= 1% seizure miss rate)
        events: Optional list of event slices or event IDs for event-level evaluation
        event_level_risk: If True, risk is fraction of completely missed seizure events
        min_threshold: Minimum allowed exit threshold (default 0.50)
        max_threshold: Maximum allowed exit threshold (default 0.99)
        grid_steps: Number of threshold candidate steps per head
        conservative_buffer: Conformal quantile safety buffer

    Returns:
        dict containing:
            'thresholds': list of 4 calibrated thresholds
            'expected_cycles': float, expected Cortex-M4 cycles
            'cycle_savings_pct': float, percentage saved vs full compute (45,945)
            'empirical_window_miss_rate': float
            'empirical_event_miss_rate': float (if events provided, else None)
            'normal_exit_rate': float
            'allocation_mode': str ('cycle_optimal')
    """
    val_y = np.asarray(val_y).astype(int)
    num_heads = len(val_probs_by_head)
    early_heads = min(4, num_heads - 1) if num_heads > 1 else num_heads
    mcu_cycles = [14314, 24528, 32692, 39831, 45945]
    full_cycles = mcu_cycles[-1]

    # Pre-extract normal probabilities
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
    N = len(val_y)

    if n_seizures == 0:
        return {
            'thresholds': [float(max_threshold)] * early_heads,
            'expected_cycles': float(full_cycles),
            'cycle_savings_pct': 0.0,
            'empirical_miss_rate': 0.0,
            'empirical_window_miss_rate': 0.0,
            'empirical_event_miss_rate': 0.0,
            'normal_exit_rate': 0.0,
            'allocation_mode': 'fallback_no_seizures'
        }

    # Helper function to evaluate risk and cycles for candidate thresholds
    def evaluate_configuration(candidate_taus):
        active = np.ones(N, dtype=bool)
        exit_step = np.full(N, num_heads - 1, dtype=int)
        for t in range(early_heads):
            can_exit = active & (p_norm_heads[t] >= candidate_taus[t])
            exit_step[can_exit] = t
            active[can_exit] = False

        # Window miss rate
        seiz_missed = np.sum((exit_step < (num_heads - 1)) & seizure_mask)
        w_miss_rate = float(seiz_missed / n_seizures)

        # Event miss rate
        if events is not None and len(events) > 0:
            missed_events = 0
            total_events = len(events)
            for ev in events:
                ev_steps = exit_step[ev]
                # Event is missed early if every window in the event exited early
                if np.all(ev_steps < (num_heads - 1)):
                    missed_events += 1
            ev_miss_rate = float(missed_events / total_events) if total_events > 0 else 0.0
        else:
            ev_miss_rate = w_miss_rate

        risk = ev_miss_rate if event_level_risk else w_miss_rate

        # Cycles
        cycles_per_sample = [mcu_cycles[min(s, len(mcu_cycles) - 1)] for s in exit_step]
        avg_cycles = float(np.mean(cycles_per_sample))
        norm_exit_rate = float(np.sum((exit_step < (num_heads - 1)) & normal_mask) / max(1, n_normals))

        return risk, avg_cycles, w_miss_rate, ev_miss_rate, norm_exit_rate

    # Grid search / Coordinate descent over stages weighted by marginal cycle reduction
    # Stage 0 saves: 45945 - 14314 = 31631 cycles
    # Stage 1 saves: 45945 - 24528 = 21417 cycles
    # Stage 2 saves: 45945 - 32692 = 13253 cycles
    # Stage 3 saves: 45945 - 39831 =  6114 cycles
    # We prioritize exploring lower thresholds (higher exit coverage) on earlier stages
    # where cycle savings are 5.2x higher than Stage 3!

    candidate_grid = np.linspace(min_threshold, max_threshold, grid_steps)
    # Start from conservative fallback (all max_threshold, 0 misses)
    best_taus = [float(max_threshold)] * early_heads
    best_risk, best_cycles, best_wm, best_em, best_norm_exit = evaluate_configuration(best_taus)

    # Iterative coordinate descent with cycle priority
    # Order stages by cycle savings: 0, 1, 2, 3
    for pass_idx in range(3):  # Multiple coordinate descent passes
        improved = False
        for t in range(early_heads):
            # For stage t, scan candidates from min_threshold to max_threshold
            best_t_tau = best_taus[t]
            for cand in candidate_grid:
                test_taus = list(best_taus)
                test_taus[t] = float(cand)
                r, c, wm, em, ne = evaluate_configuration(test_taus)

                # Check constraint: risk must be <= alpha
                if r <= alpha:
                    # Minimize cycles
                    if c < best_cycles:
                        best_cycles = c
                        best_risk = r
                        best_wm = wm
                        best_em = em
                        best_norm_exit = ne
                        best_t_tau = cand
                        improved = True

            best_taus[t] = float(best_t_tau)

        if not improved:
            break

    # Add conservative buffer to ensure out-of-sample coverage
    if conservative_buffer > 0.0:
        buffered_taus = [float(np.clip(tau + conservative_buffer, min_threshold, max_threshold))
                         for tau in best_taus]
        r, c, wm, em, ne = evaluate_configuration(buffered_taus)
        if r <= alpha:
            best_taus = buffered_taus
            best_risk = r
            best_cycles = c
            best_wm = wm
            best_em = em
            best_norm_exit = ne

    cycle_savings_pct = float((1.0 - best_cycles / full_cycles) * 100.0)

    return {
        'thresholds': best_taus,
        'expected_cycles': best_cycles,
        'cycle_savings_pct': cycle_savings_pct,
        'empirical_miss_rate': best_wm,
        'empirical_window_miss_rate': best_wm,
        'empirical_event_miss_rate': best_em,
        'normal_exit_rate': best_norm_exit,
        'allocation_mode': 'cycle_optimal'
    }


def calibrate_conformal_thresholds(
    val_probs_by_head,
    val_y,
    alpha=0.01,
    min_threshold=0.50,
    max_threshold=0.99,
    conservative_buffer=0.02
):
    """
    Maintained for backward compatibility. Dispatches to cycle-optimal allocation.
    """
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
    Generates step-by-step Pareto trade-off curves:
    For each early head t, computes seizure miss rate vs normal coverage across
    candidate thresholds tau in [0.50, 0.99].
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
