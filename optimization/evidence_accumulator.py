"""
optimization/evidence_accumulator.py

Evidence Accumulation & Decoupled Refractory Engine for Seizure Detection.

Addresses two fundamental failure modes of hard persistence/refractory logic:
  1. Persistence Filter Resets (Fragmented Seizures, e.g. Sz 2 & Sz 9):
     Strict consecutive-window persistence (e.g., continuous >=6.0s above threshold)
     instantly resets to zero on a single 1-second dip. Seizures often exhibit
     fragmented or wax-and-wane electrographic morphology.
     Solution: CUSUM / Leaky Integrator of log-likelihood ratio or suprathreshold score:
       S_t = max(0, lambda * S_{t-1} + (s_t - delta))
     A brief 1-second drop decays evidence slightly rather than obliterating it.

  2. Refractory Lockout of True Seizures (e.g. Sz 3, Sz 7, Sz 11, Sz 12):
     In hard refractory architectures, a false alarm at t_0 blinds the detector
     for 60s. If a true seizure begins at t_0 + 15s (10-55s later), it is missed.
     Solution: Decouple INTERNAL DETECTION from EXTERNAL NOTIFICATION.
     - Internal detection state tracks continuous evidence without blindness.
     - Notification refractory suppresses redundant identical notifications,
       BUT allows immediate escalation if evidence surges (H_escalate) or
       sustains into a confirmed clinical event, preventing false-alarm blindness.
"""

import numpy as np


class EvidenceAccumulator:
    """
    Leaky Integrator / CUSUM evidence accumulator with decoupled notification refractory.
    """

    def __init__(
        self,
        threshold=3.0,
        decay=0.90,
        drift=0.50,
        window_sec=4.0,
        notification_refractory_sec=60.0,
        escalate_multiplier=1.8,
        use_llr=False,
        baseline_prior=0.01,
        clear_threshold=0.5
    ):
        """
        Parameters:
            threshold: Alarm threshold for accumulated evidence S_t.
            decay: Memory retention factor lambda in [0, 1]. lambda=0.9 retains ~90% past evidence per step.
            drift: Reference level / drift subtracted at each step (s_t - drift).
            window_sec: Window length in seconds (causal latency offset).
            notification_refractory_sec: Minimum seconds between normal notifications.
            escalate_multiplier: Multiplier on threshold to trigger an escalated notification
                                 even within the notification refractory window.
            use_llr: If True, treats scores as probabilities and computes log-likelihood ratio.
            baseline_prior: Prior probability of seizure for LLR calculation.
            clear_threshold: Level to which evidence must drop to clear internal alarm state.
        """
        self.threshold = float(threshold)
        self.decay = float(decay)
        self.drift = float(drift)
        self.window_sec = float(window_sec)
        self.notification_refractory_sec = float(notification_refractory_sec)
        self.escalate_threshold = self.threshold * float(escalate_multiplier)
        self.use_llr = bool(use_llr)
        self.baseline_prior = float(baseline_prior)
        self.clear_threshold = float(clear_threshold)

        self.reset()

    def reset(self):
        """Resets accumulator internal state."""
        self.evidence = 0.0
        self.in_detection = False
        self.last_notification_time = -1e9
        self.last_timestamp = None
        self.detection_start_time = None

    def update(self, score, timestamp):
        """
        Processes a single incoming window score at timestamp (seconds).

        Returns:
            dict containing:
              - evidence: current accumulated evidence S_t
              - is_detection: bool, whether internal detector is in seizure state
              - emit_notification: bool, whether an external alert should be emitted
              - is_escalation: bool, whether this notification is an escalated alert
              - causal_time: timestamp + window_sec
        """
        t = float(timestamp)
        t_causal = t + self.window_sec

        # Check for stream gaps (> 3 * window_sec)
        if self.last_timestamp is not None and (t - self.last_timestamp) > (3.0 * self.window_sec):
            self.evidence = 0.0
            self.in_detection = False
        self.last_timestamp = t

        # Compute evidence increment
        if self.use_llr:
            p = np.clip(float(score), 1e-6, 1.0 - 1e-6)
            llr = np.log(p / (1.0 - p)) - np.log(self.baseline_prior / (1.0 - self.baseline_prior))
            increment = llr - self.drift
        else:
            increment = float(score) - self.drift

        # Leaky accumulation: S_t = max(0, lambda * S_{t-1} + increment)
        self.evidence = max(0.0, self.decay * self.evidence + increment)

        emit_notification = False
        is_escalation = False

        # Internal Detection Logic
        if not self.in_detection:
            if self.evidence >= self.threshold:
                self.in_detection = True
                self.detection_start_time = t_causal

                # Check Notification Governor
                time_since_last_alert = t_causal - self.last_notification_time
                if time_since_last_alert >= self.notification_refractory_sec:
                    emit_notification = True
                    self.last_notification_time = t_causal
                else:
                    # Inside refractory from a prior alarm:
                    # Check if evidence surges to escalation threshold (true seizure override)
                    if self.evidence >= self.escalate_threshold:
                        emit_notification = True
                        is_escalation = True
                        self.last_notification_time = t_causal
        else:
            # Already in detection state: check for escalation if previously throttled
            time_since_last_alert = t_causal - self.last_notification_time
            if self.evidence >= self.escalate_threshold and time_since_last_alert >= 15.0:
                emit_notification = True
                is_escalation = True
                self.last_notification_time = t_causal

            # Clear state when evidence subsides
            if self.evidence < self.clear_threshold:
                self.in_detection = False
                self.detection_start_time = None

        return {
            "evidence": self.evidence,
            "is_detection": self.in_detection,
            "emit_notification": emit_notification,
            "is_escalation": is_escalation,
            "causal_time": t_causal
        }

    def process_stream(self, scores, window_times):
        """
        Processes a full continuous array of scores.

        Returns:
            notification_times: list of causal timestamps where notifications were emitted
            detection_times: list of causal timestamps where internal detections initiated
            evidence_trace: 1D numpy array of accumulated evidence values S_t
        """
        self.reset()
        scores = np.asarray(scores, dtype=float)
        window_times = np.asarray(window_times, dtype=float)
        n = len(scores)

        notification_times = []
        detection_times = []
        evidence_trace = np.zeros(n, dtype=np.float32)

        prev_in_detection = False

        for i in range(n):
            res = self.update(scores[i], window_times[i])
            evidence_trace[i] = res["evidence"]

            if res["is_detection"] and not prev_in_detection:
                detection_times.append(res["causal_time"])
            prev_in_detection = res["is_detection"]

            if res["emit_notification"]:
                notification_times.append(res["causal_time"])

        return notification_times, detection_times, evidence_trace


def compute_evidence_alarms(
    scores,
    window_times,
    threshold=3.0,
    decay=0.90,
    drift=0.50,
    window_sec=4.0,
    notification_refractory_sec=60.0,
    escalate_multiplier=1.8,
    use_llr=False,
    baseline_prior=0.01
):
    """
    Convenience function returning notification timestamps and evidence trace.
    Drop-in alternative to compute_alarms().
    """
    acc = EvidenceAccumulator(
        threshold=threshold,
        decay=decay,
        drift=drift,
        window_sec=window_sec,
        notification_refractory_sec=notification_refractory_sec,
        escalate_multiplier=escalate_multiplier,
        use_llr=use_llr,
        baseline_prior=baseline_prior
    )
    notif_times, det_times, trace = acc.process_stream(scores, window_times)
    return notif_times, det_times, trace
