"""
optimization/temporal_smoothing.py

Hysteresis: instead of declaring "seizure" the instant a single window
flags positive, require several consecutive positive windows first.
Single-window false positives are common in real detection systems --
smoothing trades a small amount of detection speed for a real reduction
in false alarms, which matters a lot for something worn all day.
"""

import numpy as np


def apply_hysteresis(preds, consecutive_required=2, seizure_class=1):
    """
    preds: array of per-window predictions, IN TIME ORDER
    consecutive_required: how many in a row before declaring an alarm
    Returns a new array, same length, with isolated single-window
    positives suppressed unless they're part of a run.
    """
    smoothed = np.zeros_like(preds)
    run_length = 0
    for i, p in enumerate(preds):
        run_length = run_length + 1 if p == seizure_class else 0
        if run_length >= consecutive_required:
            smoothed[i] = seizure_class
    return smoothed


def false_alarm_rate(preds, true_labels, seizure_class=1, normal_class=0):
    """Fraction of NORMAL windows incorrectly flagged as seizure."""
    normal_mask = true_labels == normal_class
    if normal_mask.sum() == 0:
        return None
    false_alarms = np.sum(preds[normal_mask] == seizure_class)
    return false_alarms / normal_mask.sum()


def compare_smoothing(preds, true_labels, consecutive_required=2, seizure_class=1):
    """Prints and returns false alarm rate before/after smoothing."""
    raw_far = false_alarm_rate(preds, true_labels, seizure_class)
    smoothed_preds = apply_hysteresis(preds, consecutive_required, seizure_class)
    smoothed_far = false_alarm_rate(smoothed_preds, true_labels, seizure_class)

    print(f"Raw false alarm rate:      {raw_far:.4f}" if raw_far is not None else "Raw false alarm rate: N/A")
    print(f"Smoothed false alarm rate: {smoothed_far:.4f}" if smoothed_far is not None else "Smoothed: N/A")
    if raw_far:
        reduction = (1 - smoothed_far / raw_far) * 100
        print(f"False alarm reduction: {reduction:.1f}%")

    return {
        "raw_false_alarm_rate": raw_far,
        "smoothed_false_alarm_rate": smoothed_far,
        "smoothed_preds": smoothed_preds,
    }


if __name__ == "__main__":
    fake_preds = np.array([0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0])
    fake_labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0])
    compare_smoothing(fake_preds, fake_labels, consecutive_required=2)
