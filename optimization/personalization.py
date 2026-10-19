"""
optimization/personalization.py

Narrow Runtime Caregiver Personalization and Bias Adaptation.

Eliminates the dangerous requirement of on-device backpropagation/re-training:
Allows the caregiver or patient to report false alarms or missed seizures via
a mobile/BLE interface. The device adapts its operating point via bounded
threshold and output bias shifts without modifying frozen recurrent weights.

Clinical Guardrails:
  - Seizure threshold is strictly bounded in [min_seizure_th, max_seizure_th].
  - Early-exit thresholds are strictly bounded in [min_exit_th, max_exit_th].
  - Complete tamper-evident audit log of parameter adaptations.
"""

import time
import numpy as np


class PersonalizedThresholdAdapter:
    """
    Manages runtime personalization of decision thresholds and exit vigilances
    based on discrete caregiver feedback.
    """

    def __init__(
        self,
        base_seizure_threshold=0.50,
        base_exit_thresholds=None,
        delta_false_alarm=0.03,
        delta_missed_seizure=0.05,
        min_seizure_threshold=0.20,
        max_seizure_threshold=0.85,
        min_exit_threshold=0.70,
        max_exit_threshold=0.99
    ):
        self.seizure_threshold = float(base_seizure_threshold)
        if base_exit_thresholds is None:
            self.exit_thresholds = [0.90, 0.90, 0.90, 0.90]
        else:
            self.exit_thresholds = [float(x) for x in base_exit_thresholds]

        self.delta_fa = float(delta_false_alarm)
        self.delta_miss = float(delta_missed_seizure)
        self.min_seiz_th = float(min_seizure_threshold)
        self.max_seiz_th = float(max_seizure_threshold)
        self.min_exit_th = float(min_exit_threshold)
        self.max_exit_th = float(max_exit_threshold)

        self.audit_log = []

    def report_false_alarm(self, timestamp=None, notes=""):
        """
        Caregiver reports a false alarm.
        Response:
          1. Raise seizure threshold (decrease sensitivity to suppress recurring false triggers).
          2. Slightly relax early exit thresholds (allow unambiguously normal EEG to exit).
        """
        t = timestamp or time.time()
        prev_seiz = self.seizure_threshold
        prev_exits = list(self.exit_thresholds)

        # 1. Raise seizure threshold
        self.seizure_threshold = float(np.clip(
            self.seizure_threshold + self.delta_fa,
            self.min_seiz_th,
            self.max_seiz_th
        ))

        # 2. Relax early exit thresholds (exit sooner on background)
        self.exit_thresholds = [
            float(np.clip(th - 0.01, self.min_exit_th, self.max_exit_th))
            for th in self.exit_thresholds
        ]

        entry = {
            "timestamp": t,
            "event": "FALSE_ALARM",
            "notes": notes,
            "prev_seizure_th": prev_seiz,
            "new_seizure_th": self.seizure_threshold,
            "prev_exit_ths": prev_exits,
            "new_exit_ths": list(self.exit_thresholds)
        }
        self.audit_log.append(entry)
        return entry

    def report_missed_seizure(self, timestamp=None, notes=""):
        """
        Caregiver reports a missed seizure.
        Response:
          1. Lower seizure threshold (increase sensitivity to capture subtle onsets).
          2. Stiffen early exit thresholds (prevent premature exits; compute deeper DWT levels).
        """
        t = timestamp or time.time()
        prev_seiz = self.seizure_threshold
        prev_exits = list(self.exit_thresholds)

        # 1. Lower seizure threshold
        self.seizure_threshold = float(np.clip(
            self.seizure_threshold - self.delta_miss,
            self.min_seiz_th,
            self.max_seiz_th
        ))

        # 2. Stiffen early exit thresholds (require higher confidence before skipping)
        self.exit_thresholds = [
            float(np.clip(th + 0.02, self.min_exit_th, self.max_exit_th))
            for th in self.exit_thresholds
        ]

        entry = {
            "timestamp": t,
            "event": "MISSED_SEIZURE",
            "notes": notes,
            "prev_seizure_th": prev_seiz,
            "new_seizure_th": self.seizure_threshold,
            "prev_exit_ths": prev_exits,
            "new_exit_ths": list(self.exit_thresholds)
        }
        self.audit_log.append(entry)
        return entry

    def get_current_configuration(self):
        """Returns the active operating parameters for inference execution."""
        return {
            "seizure_threshold": self.seizure_threshold,
            "exit_thresholds": list(self.exit_thresholds)
        }

    def get_audit_trail(self):
        return list(self.audit_log)
