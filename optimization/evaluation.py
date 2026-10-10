"""
Person C: Shared evaluation + infrastructure
Everyone calls THIS file to score their models, so the whole team is
judging "good" by the same yardstick from Week 1 onward.
"""

import numpy as np
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix
import matplotlib.pyplot as plt


def evaluate(y_true, y_pred, model_name="model"):
    """Print and return standard metrics for a seizure detector."""
    acc = accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred, zero_division=0)   # did we catch the seizures
    precision = precision_score(y_true, y_pred, zero_division=0)  # were our alarms real
    cm = confusion_matrix(y_true, y_pred)

    print(f"--- {model_name} ---")
    print(f"Accuracy:    {acc:.3f}")
    print(f"Sensitivity: {sensitivity:.3f}  (fraction of real seizures caught)")
    print(f"Precision:   {precision:.3f}  (fraction of alarms that were real)")
    print(f"Confusion matrix:\n{cm}")

    return {
        "accuracy": acc,
        "sensitivity": sensitivity,
        "precision": precision,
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
