"""
classifier/training_utils.py

Utilities for PyTorch model training, patient-isolated validation splits,
balanced class weights, and patient anomaly score fusion.
"""

import re
import numpy as np
import torch
import torch.nn as nn


def get_device(device=None):
    if device is not None:
        return torch.device(device) if isinstance(device, str) else device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def balanced_class_weights(y, num_classes=2, device=None):
    counts = np.bincount(np.asarray(y, dtype=int), minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0
    weights = len(y) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def extract_patient_id(identifier):
    """
    Extracts the patient ID (e.g. 'sub-002') from a recording name, file path, or group tag.
    Examples:
      'sub-002_ses-01_task-szMonitoring_run-01_eeg' -> 'sub-002'
      'data/seizeit2/sub-001/ses-01/eeg/...' -> 'sub-001'
    """
    m = re.search(r"(sub-\d+)", str(identifier))
    if m:
        return m.group(1)
    # Fallback to splitting by underscores or path separators
    clean = str(identifier).replace("\\", "/").split("/")[-1]
    parts = clean.split("_")
    return parts[0] if parts else str(identifier)


def patient_strict_split(groups, test_patient_ids, val_patient_ids=None):
    """
    Strict Patient-Level Train/Validation/Test Split.
    Guarantees that ALL runs/recordings belonging to test_patient_ids are strictly held out.
    Zero patient leakage between train, val, and test.

    Parameters:
        groups: Array of recording names or patient tags per sample/window.
        test_patient_ids: List of patient IDs held out for testing (e.g. ['sub-002']).
        val_patient_ids: Optional list of patient IDs held out for validation.

    Returns:
        train_mask, val_mask, test_mask: Boolean masks of same length as groups.
    """
    p_ids = np.array([extract_patient_id(g) for g in groups])
    test_set = set(test_patient_ids) if isinstance(test_patient_ids, (list, tuple, set)) else {test_patient_ids}
    val_set = set(val_patient_ids) if val_patient_ids else set()

    test_mask = np.isin(p_ids, list(test_set))
    val_mask = np.isin(p_ids, list(val_set)) if val_set else np.zeros_like(test_mask)
    train_mask = ~(test_mask | val_mask)

    return train_mask, val_mask, test_mask


class PatientAnomalyScorer:
    """
    Lightweight, constant-memory patient anomaly scorer.
    Fits on the wearer's initial resting baseline (e.g. first 15-30 minutes)
    using robust median and Median Absolute Deviation (MAD), or Mahalanobis distance.
    Computes an out-of-distribution anomaly score for incoming windows.
    Fuses supervised classifier posteriors with baseline anomaly deviations,
    recovering low-amplitude focal non-motor seizures that lack surface high-frequency surges.
    """

    def __init__(self, eps=1e-6):
        self.eps = eps
        self.median = None
        self.mad = None
        self.is_fitted = False

    def fit(self, baseline_features):
        """
        Fits baseline reference statistics on wearer's resting baseline.
        baseline_features: (N_calib, n_features) array.
        """
        feats = np.asarray(baseline_features, dtype=np.float64)
        if feats.ndim == 1:
            feats = feats[:, np.newaxis]

        self.median = np.median(feats, axis=0)
        deviations = np.abs(feats - self.median)
        # 1.4826 scale factor for normal distribution MAD parity
        self.mad = np.median(deviations, axis=0) * 1.4826 + self.eps
        self.is_fitted = True

    def score(self, features):
        """
        Computes robust Mahalanobis/Z-score anomaly metric:
        anomaly_score = sqrt(sum(((x - median) / MAD)^2) / d)
        """
        if not self.is_fitted:
            raise RuntimeError("PatientAnomalyScorer must be fitted before scoring.")

        feats = np.asarray(features, dtype=np.float64)
        single = (feats.ndim == 1)
        if single:
            feats = feats[np.newaxis, :]

        z = (feats - self.median) / self.mad
        # Root mean square z-score deviation across features
        anom = np.sqrt(np.mean(z ** 2, axis=-1))

        return float(anom[0]) if single else anom

    def fuse(self, supervised_prob, anomaly_score, beta=0.35, anomaly_scale=3.0):
        """
        Fuses supervised seizure probability with baseline anomaly score:
        p_fused = 1 - (1 - p_sup) * exp(-beta * max(0, anom - 1))
        When anom <= 1.0 (normal variation), p_fused = p_sup.
        When anom > 1.0 (anomalous ictal/pre-ictal baseline deviation), evidence is boosted.
        """
        p_sup = np.clip(np.asarray(supervised_prob, dtype=np.float64), 0.0, 1.0)
        anom = np.asarray(anomaly_score, dtype=np.float64)

        excess_anom = np.maximum(0.0, anom - 1.0) / float(anomaly_scale)
        boost_factor = 1.0 - np.exp(-float(beta) * excess_anom)
        p_fused = p_sup + (1.0 - p_sup) * boost_factor

        return np.clip(p_fused, 0.0, 1.0)
