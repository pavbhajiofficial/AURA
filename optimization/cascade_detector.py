"""
optimization/cascade_detector.py

Two-Stage Hardware-Aware Asymmetric Cascade Seizure Detector.
Designed for Micro-Energy Biopotential Inference on Nordic nRF52840.

Architectural Design & Empirical Finding:
  - Stage 1 (Continuous Screener, Always-On):
    Ultra-low-power calibrated dual-channel Line-Length detector (0 MACs, 0 weights).
  - Stage 2 (Event Verifier, Event-Driven Wake):
    Trained specifically on Stage 1's false positive distributions (chewing, electrode shift).
  - Empirical Outcome (Refutation & Retirement):
    Leave-one-patient-out evaluation on SeizeIT2 revealed that the Stage 2 verifier drops
    sensitivity from 64.3% (9/14) to 21.4% (3/14) at ~48 FA/24h. In ultra-low-channel-count (2-channel)
    BTE biopotentials, adding second-stage verification discards genuine ictal patterns.
    The cascade candidate is therefore documented, evaluated, and retired.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


class TwoStageCascadeDetector:
    def __init__(self, stage1_threshold=3.5, stage2_threshold=0.5):
        self.stage1_threshold = float(stage1_threshold)
        self.stage2_threshold = float(stage2_threshold)
        self.stage2_model = None
        self.is_trained = False

    def train_stage2_on_false_positives(self, X_cal, y_true, s_line_length):
        """
        Trains Stage 2 verifier specifically on:
        - All true ictal seizure windows (y == 1).
        - Hard false positives passed by Stage 1 (s_line_length >= stage1_threshold AND y == 0).

        This focuses the verifier's capacity specifically on discriminating genuine
        seizure dynamics from the exact artifact bursts that fool line-length thresholding.
        """
        # Identify Stage 1 candidate activations
        stage1_candidates = (s_line_length >= self.stage1_threshold)

        # Candidate positives and hard false positives
        cand_sz = np.where(y_true == 1)[0]
        hard_fp = np.where(stage1_candidates & (y_true == 0))[0]

        if len(cand_sz) == 0:
            raise ValueError("Training data contains no seizure windows for Stage 2 training.")

        if len(hard_fp) == 0:
            # Fallback: if no hard false positives at this threshold, take highest line-length negatives
            neg_idx = np.where(y_true == 0)[0]
            sorted_neg = neg_idx[np.argsort(-s_line_length[neg_idx])]
            hard_fp = sorted_neg[:min(len(sorted_neg), 5000)]

        # Sample a balanced subset of background and hard false positives
        train_indices = np.concatenate([cand_sz, hard_fp])
        np.random.seed(42)
        np.random.shuffle(train_indices)

        X_train = X_cal[train_indices].reshape(len(train_indices), -1)
        y_train = y_true[train_indices]

        # Compact, robust L2-regularized logistic regression verifier
        self.stage2_model = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=300,
            class_weight="balanced",
            random_state=42
        )
        self.stage2_model.fit(X_train, y_train)
        self.is_trained = True

        return {
            "n_true_ictal_train": int(len(cand_sz)),
            "n_hard_fp_train": int(len(hard_fp)),
            "stage1_trigger_rate_train_pct": float(np.mean(stage1_candidates) * 100.0)
        }

    def predict_stream(self, X_cal, s_line_length):
        """
        Streaming execution of the two-stage cascade:
        1. Evaluate Stage 1 (s_line_length >= stage1_threshold).
        2. If Stage 1 is FALSE: output score = 0.0, Stage 2 remains asleep (0 compute).
        3. If Stage 1 is TRUE: wake Stage 2 verifier and compute verification score.
        """
        n_windows = len(s_line_length)
        cascade_scores = np.zeros(n_windows, dtype=np.float32)
        stage2_wakes = 0

        stage1_active = (s_line_length >= self.stage1_threshold)
        active_indices = np.where(stage1_active)[0]
        stage2_wakes = len(active_indices)

        if stage2_wakes > 0 and self.is_trained:
            X_active = X_cal[active_indices].reshape(len(active_indices), -1)
            p_stage2 = self.stage2_model.predict_proba(X_active)[:, 1]
            cascade_scores[active_indices] = p_stage2.astype(np.float32)

        stage2_wake_pct = (stage2_wakes / max(1, n_windows)) * 100.0

        return cascade_scores, stage2_wake_pct
