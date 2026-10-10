"""
optimization/wake_gate.py

Cheap, always-on energy check that only invokes the full classifier when
an incoming window looks suspicious. This is the power-saving front door
to the pipeline -- deliberately simple, since its whole value is being
cheap to run continuously.
"""

import numpy as np


def energy_check(window):
    """Sum of squared amplitude -- a fast, cheap 'is anything happening' check."""
    return np.sum(window ** 2)


def wake_gate_predict(window, classifier_fn, threshold, feature_fn):
    """
    classifier_fn: function that takes extracted features and returns a prediction
    feature_fn:    the feature extraction function feeding the classifier
    Returns (prediction, classifier_was_invoked)
    """
    energy = energy_check(window)
    if energy < threshold:
        return 0, False  # "normal" -- full classifier NOT invoked
    features = feature_fn(window)
    prediction = classifier_fn(features)
    return prediction, True  # full classifier WAS invoked


def calibrate_threshold(normal_windows, percentile=95):
    """
    Pick a threshold from known-normal data: set it just above the typical
    energy of normal windows, so normal windows rarely trigger the full
    classifier, but genuinely unusual activity does.
    """
    energies = [energy_check(w) for w in normal_windows]
    return np.percentile(energies, percentile)


if __name__ == "__main__":
    fake_normal = [np.random.randn(1, 1024) * 0.5 for _ in range(50)]
    threshold = calibrate_threshold(fake_normal)
    print(f"Calibrated threshold: {threshold:.2f}")
    print("Wire real normal-labeled windows from your dataset into calibrate_threshold()")
    print("once Person A's pipeline is producing real labeled windows.")
