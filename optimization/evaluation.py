"""
Person C: Shared evaluation + infrastructure
Everyone calls THIS file to score their models, so the whole team is
judging "good" by the same yardstick from Week 1 onward.
"""

import numpy as np
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix
import matplotlib.pyplot as plt


def evaluate(y_true, y_pred, model_name="model", window_sec=4, stride_sec=1.0, n_channels=1, total_hours=None, use_persistence=True):
    """
    Print and return standard clinical metrics for an edge seizure detector.
    Correctly accounts for channel stacking and overlapping window strides in total_hours.
    """
    acc = accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred, zero_division=0)   # did we catch the seizures
    precision = precision_score(y_true, y_pred, zero_division=0)  # were our alarms real
    cm = confusion_matrix(y_true, y_pred)

    total_seizures = int(np.sum(y_true == 1))
    seizures_caught = int(np.sum((y_pred == 1) & (y_true == 1)))
    false_alarm_windows = int(np.sum((y_pred == 1) & (y_true == 0)))
    sensitivity = (recall_score(y_true, y_pred, zero_division=0) if total_seizures > 0 else None)

    # Compute false alarms per hour with correct hour accounting across channels
    if total_hours is None:
        effective_step_sec = stride_sec if stride_sec is not None else window_sec
        total_hours = ((len(y_true) / max(1, n_channels)) * effective_step_sec) / 3600.0 if len(y_true) > 0 else 0.0

    if total_hours <= 0:
        total_hours = 0.001

    if use_persistence and len(y_pred) > 0:
        # 8s persistence alarm logic with causal alarm timing
        step = stride_sec if stride_sec is not None else window_sec
        w_times = np.arange(len(y_pred)) * step
        from eval_utils import compute_alarms
        alarm_times, _ = compute_alarms(
            y_pred, w_times, window_sec=window_sec,
            raise_persist_sec=8.0, clear_persist_sec=20.0, refractory_sec=60.0
        )
        # Any alarm occurring during normal periods
        fa_events = 0
        for at in alarm_times:
            # Alarm was fired on window starting at at - window_sec
            idx = max(0, min(int(round((at - window_sec) / step)), len(y_true) - 1))
            if y_true[idx] == 0:
                fa_events += 1
    else:
        transitions = np.diff(np.concatenate([[0], (y_pred == 1).astype(int)])) == 1
        fa_events = int(np.sum(transitions & (y_true == 0)))

    fa_per_hour = fa_events / max(0.001, total_hours)

    print(f"--- {model_name} ---")
    print(f"Accuracy:            {acc:.3f}")
    print(f"Sensitivity:         {sensitivity:.3f}  ({seizures_caught}/{total_seizures} seizure windows caught)")
    print(f"Precision:           {precision:.3f}  (fraction of alarms that were real)")
    print(f"False Alarms/Hour:   {fa_per_hour:.2f}  ({fa_events} false alarm events over {total_hours:.2f} hours)")
    print(f"Confusion matrix:\n{cm}")

    return {
        "accuracy": acc,
        "sensitivity": sensitivity,
        "precision": precision,
        "seizures_caught": seizures_caught,
        "total_seizures": total_seizures,
        "false_alarm_events": fa_events,
        "false_alarm_windows": false_alarm_windows,
        "fa_per_hour": fa_per_hour,
        "total_hours": total_hours,
        "confusion_matrix": cm,
    }



def plot_eeg_window(window, sfreq, title="EEG window"):
    """Quick sanity-check plot: what does one window actually look like?"""
    time = np.arange(window.shape[1]) / sfreq
    plt.figure(figsize=(10, 4))
    for ch in range(min(3, window.shape[0])):
        plt.plot(time, window[ch], label=f"channel {ch}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # Try loading Person B's actual results first; fall back to a dummy
    # sanity check if that file doesn't exist yet.
    try:
        import joblib

        clf = joblib.load("classifier/saved_models/baseline_rf.pkl")
        X_test = np.load("classifier/saved_models/X_test.npy")
        y_test = np.load("classifier/saved_models/y_test.npy")
        y_pred = clf.predict(X_test)
        evaluate(y_test, y_pred, model_name="baseline (Random Forest)")
    except FileNotFoundError:
        print("No trained model found yet -- running a dummy sanity check instead.\n")
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 0, 0, 1])
        evaluate(y_true, y_pred, model_name="dummy test")
