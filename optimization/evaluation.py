"""
Person C: Shared evaluation + infrastructure
Everyone calls THIS file to score their models, so the whole team is
judging "good" by the same yardstick from Week 1 onward.
"""

import numpy as np
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix
import matplotlib.pyplot as plt


def evaluate(y_true, y_pred, model_name="model", window_sec=4, stride_sec=1.0):
    """Print and return standard clinical metrics for an edge seizure detector."""
    acc = accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred, zero_division=0)   # did we catch the seizures
    precision = precision_score(y_true, y_pred, zero_division=0)  # were our alarms real
    cm = confusion_matrix(y_true, y_pred)

    total_seizures = int(np.sum(y_true == 1))
    seizures_caught = int(np.sum((y_pred == 1) & (y_true == 1)))
    false_alarm_windows = int(np.sum((y_pred == 1) & (y_true == 0)))

    # Compute false alarms per hour
    effective_step_sec = stride_sec if stride_sec is not None else window_sec
    total_hours = (len(y_true) * effective_step_sec) / 3600.0 if len(y_true) > 0 else 1.0
    transitions = np.diff(np.concatenate([[0], (y_pred == 1).astype(int)])) == 1
    fa_events = int(np.sum(transitions & (y_true == 0)))
    fa_per_hour = fa_events / max(0.01, total_hours)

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
