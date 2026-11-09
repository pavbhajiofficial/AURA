"""
optimization/eval_utils.py

Clinically Rigorous, Strictly Causal Event-Based Evaluation for Wearable EEG:
  1. Strictly Causal Window Timing:
     A window spanning [t_start, t_start + window_sec] cannot be classified until
     t_start + window_sec. The earliest an alarm on that window can physically fire
     is t_causal = t_start + window_sec. Delays are measured strictly against t_causal.
  2. Persistence Alarm Filter (in Seconds):
     - raise_persist_sec (default 6.0s): requires sustained positive detection
       spanning at least 6.0s before firing an alarm (4.0s window + 6.0s persist = 10.0s floor).
       Prevents flicker false alarms.
     - clear_persist_sec (default 20.0s): requires 20.0s of continuous normal state
       to clear the active alarm.
     - refractory_sec (default 60.0s): suppresses redundant re-triggers within
       60s of a detected seizure episode.
     - max_gap_sec (default 2.5s): recording gaps reset persistence counters.
  3. Strict Pre-ictal Tolerance Characterization (0s, 10s, 30s):
     - pre_tol = 0s: Strict clinical detection on or after annotated onset.
     - pre_tol = 10s / 30s: Early warnings before annotated electrical/clinical onset.
  4. Honest Metric Guards:
     - Recordings with 0 seizures report sensitivity = None (never 1.0 or 0.0).
     - Explicit recording duration required (no silent defaulting to 1 hour).
     - Missed seizure delay sentinel is strictly None.
"""

import numpy as np
try:
    from evidence_accumulator import EvidenceAccumulator, compute_evidence_alarms
except ImportError:
    try:
        from optimization.evidence_accumulator import EvidenceAccumulator, compute_evidence_alarms
    except ImportError:
        EvidenceAccumulator = None
        compute_evidence_alarms = None


def compute_alarms(
    predictions,
    window_times,
    window_sec=4.0,
    raise_persist_sec=6.0,
    clear_persist_sec=20.0,
    refractory_sec=60.0,
    max_gap_sec=None,
    seizure_class=1
):
    """
    Applies temporal persistence and refractory constraints to window predictions.
    Computes alarms at strictly causal times (window_start + window_sec).
    
    Parameters:
      predictions: 1D array of binary predictions (1=seizure, 0=normal).
      window_times: 1D array of start timestamps (seconds) for each window.
      window_sec: window duration in seconds (added to start time for causal alarm time).
      raise_persist_sec: seconds of continuous positive detection required to raise alarm.
      clear_persist_sec: seconds of continuous normal state required to clear alarm.
      refractory_sec: minimum seconds after an alarm before a new alarm can be declared.
      max_gap_sec: if time between consecutive windows exceeds this, reset persistence.
                   If None, defaults dynamically to max(2.5s, 1.5 * median_stride).
      seizure_class: label for seizure prediction.
      
    Returns:
      alarm_times: list of strictly causal timestamps (seconds) when new alarms fired.
      smoothed_binary: binary array of same length as predictions indicating alarm state.
    """
    n = len(predictions)
    if n == 0:
        return [], np.zeros(0, dtype=int)

    # Dynamic gap adaptation to window stride
    if max_gap_sec is None:
        if n > 1:
            med_stride = float(np.median(np.diff(window_times)))
            max_gap_sec = max(2.5, med_stride * 1.5)
        else:
            max_gap_sec = 2.5

    alarm_times = []
    smoothed_binary = np.zeros(n, dtype=int)

    in_alarm = False
    time_pos_start = None
    time_neg_start = None
    last_alarm_time = -1e9
    last_time = window_times[0]

    for i in range(n):
        t_start = float(window_times[i])
        t_causal = t_start + float(window_sec)
        pred = int(predictions[i] == seizure_class)

        # Gap detection: if data was dropped or disjoint segments
        if (t_start - last_time) > max_gap_sec:
            time_pos_start = None
            if in_alarm:
                in_alarm = False
                time_neg_start = None

        last_time = t_start

        if not in_alarm:
            if pred == 1:
                if time_pos_start is None:
                    time_pos_start = t_start
                elapsed = t_start - time_pos_start
                if elapsed >= raise_persist_sec:
                    # Check refractory period against causal alarm times
                    if (t_causal - last_alarm_time) >= refractory_sec:
                        in_alarm = True
                        alarm_times.append(t_causal)
                        last_alarm_time = t_causal
                        time_neg_start = None
                    else:
                        # Inside refractory window; stay quiet
                        pass
            else:
                time_pos_start = None
        else:
            smoothed_binary[i] = 1
            if pred == 0:
                if time_neg_start is None:
                    time_neg_start = t_start
                if (t_start - time_neg_start) >= clear_persist_sec:
                    in_alarm = False
                    time_neg_start = None
                    time_pos_start = None
            else:
                time_neg_start = None

        if in_alarm:
            smoothed_binary[i] = 1

    return alarm_times, smoothed_binary


def evaluate_events(
    alarm_times,
    seizure_intervals,
    total_duration_sec=None,
    window_times=None,
    window_sec=4.0,
    preictal_tolerance_sec=0.0,
    warmup_sec=0.0
):
    """
    Matches alarm timestamps to ground-truth clinical seizure intervals [(onset, offset), ...].
    
    Parameters:
      alarm_times: list of float causal timestamps (seconds) when alarms fired.
      seizure_intervals: list of (onset_sec, offset_sec).
      total_duration_sec: total continuous recording duration in seconds (required or inferred).
      window_times: array of window start times to infer duration if total_duration_sec is None.
      window_sec: window duration used for duration inference.
      preictal_tolerance_sec: alarms up to this many seconds before annotated onset
                              are considered valid early detections (default 0.0s for strict onset).
      warmup_sec: startup warm-up exclusion window in seconds (default 0.0s). Any alarm with
                  timestamp < warmup_sec is never counted as a seizure detection and is always
                  counted as a false alarm.
                              
    Returns dict containing clinical event sensitivity, false alarm rate, and delays.
    """
    if total_duration_sec is None:
        if window_times is not None and len(window_times) > 0:
            dt = (window_times[1] - window_times[0]) if len(window_times) > 1 else window_sec
            total_duration_sec = float(window_times[-1] - window_times[0] + dt)
        else:
            raise ValueError("Explicit recording duration (total_duration_sec or non-empty window_times) must be provided.")

    if total_duration_sec <= 0:
        raise ValueError(f"Recording duration must be positive, got {total_duration_sec}s.")

    warmup_sec = float(warmup_sec)
    total_hours = total_duration_sec / 3600.0
    n_seizures = len(seizure_intervals)

    matched_alarms = set()
    delays = []
    seizures_caught = 0

    for (onset, offset) in seizure_intervals:
        earliest_hit = None
        for a_idx, a_t in enumerate(alarm_times):
            # Alarms before warm-up completion never count as detections (remain FAs)
            if float(a_t) < warmup_sec:
                continue
            # Alarm matches if causal alarm time occurs between (onset - tolerance) and offset
            if (onset - preictal_tolerance_sec) <= a_t <= offset:
                if earliest_hit is None or a_t < earliest_hit:
                    earliest_hit = a_t
                matched_alarms.add(a_idx)

        if earliest_hit is not None:
            delay = float(earliest_hit - onset)
            delays.append(delay)
            seizures_caught += 1
        else:
            # Missed seizure sentinel: strictly None (never -1.0)
            delays.append(None)

    # Any alarm not matching a seizure (including < warmup_sec) is a false alarm
    n_fa = len(alarm_times) - len(matched_alarms)
    fa_per_hour = n_fa / max(0.001, total_hours)

    # If 0 seizures present, sensitivity is undefined (None), NOT 1.0!
    sensitivity = (seizures_caught / n_seizures) if n_seizures > 0 else None
    valid_delays = [d for d in delays if d is not None]

    median_delay = float(np.median(valid_delays)) if valid_delays else None
    mean_delay = float(np.mean(valid_delays)) if valid_delays else None

    # Compute sensitivity across standard tolerances (0s strict, 10s, 30s)
    sens_by_tol = {}
    for tol in [0.0, 10.0, 30.0]:
        if n_seizures == 0:
            sens_by_tol[f"sensitivity_pre{int(tol)}s"] = None
        else:
            caught = 0
            for (onset, offset) in seizure_intervals:
                if any(float(a_t) >= warmup_sec and (onset - tol) <= a_t <= offset for a_t in alarm_times):
                    caught += 1
            sens_by_tol[f"sensitivity_pre{int(tol)}s"] = caught / n_seizures

    res = {
        "n_seizures": n_seizures,
        "seizures_caught": seizures_caught,
        "sensitivity": sensitivity,
        "false_alarm_events": n_fa,
        "total_hours": total_hours,
        "fa_per_hour": fa_per_hour,
        "delays": delays,
        "valid_delays": valid_delays,
        "median_delay": median_delay,
        "mean_delay": mean_delay,
        "preictal_tolerance_sec": preictal_tolerance_sec,
        "warmup_sec": warmup_sec,
    }
    res.update(sens_by_tol)
    return res


def evaluate_recording_stream(
    predictions,
    window_times,
    seizure_intervals,
    window_sec=4.0,
    total_duration_sec=None,
    raise_persist_sec=6.0,
    clear_persist_sec=20.0,
    refractory_sec=60.0,
    max_gap_sec=2.5,
    preictal_tolerance_sec=0.0,
    warmup_sec=0.0
):
    """
    Evaluates continuous window predictions from one recording with real timestamps.
    """
    alarm_times, smoothed_binary = compute_alarms(
        predictions,
        window_times,
        window_sec=window_sec,
        raise_persist_sec=raise_persist_sec,
        clear_persist_sec=clear_persist_sec,
        refractory_sec=refractory_sec,
        max_gap_sec=max_gap_sec,
    )
    res = evaluate_events(
        alarm_times,
        seizure_intervals,
        total_duration_sec=total_duration_sec,
        window_times=window_times,
        window_sec=window_sec,
        preictal_tolerance_sec=preictal_tolerance_sec,
        warmup_sec=warmup_sec,
    )
    res["alarm_times"] = alarm_times
    res["smoothed_binary"] = smoothed_binary
    return res


def summarize_delays(delays):
    """Prints clean summary of onset detection latencies."""
    valid = [d for d in delays if d is not None]
    n_missed = len(delays) - len(valid)
    print(f"Seizures: {len(delays)} | Caught: {len(valid)} | Missed: {n_missed}")
    if valid:
        print(f"  Median Delay : {np.median(valid):+.1f} s")
        print(f"  Mean Delay   : {np.mean(valid):+.1f} s")
        print(f"  Min Delay    : {np.min(valid):+.1f} s")
        print(f"  Max Delay    : {np.max(valid):+.1f} s")
    else:
        print("  No seizures detected (all delays None).")
