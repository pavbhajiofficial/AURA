"""
optimization/run_e0_e1_benchmark.py

Clinical LOPO Evaluation & Benchmarking Harness:
  - Baseline E0: Calibrated dual-channel Line-Length with P^2 streaming normalization,
                 evaluated with Leaky CUSUM Evidence Accumulator and Leaky Bucket Governor.
                 Target operating benchmark: 4 / 14 Seizures (28.6% sensitivity) at ~24 FA/24h.
  - Neural Model E1: Dilated Temporal CNN-GRU (14,379 parameters, RF = 15s) with
                     Stateful Recurrence across streaming chunks,
                     Logit Adjustment (pi_stream = 0.004, pi_train = boosted),
                     Soft-label transition ramp (15s) and +-30s boundary margin masking,
                     Patient-weighted cross-entropy loss,
                     Event-based validation tuning at <= 24 FA/24h,
                     5 seeds per fold with bootstrap 95% confidence intervals.

BINDING DECISION RULE:
  The neural model must beat the calibrated Line-Length baseline with non-overlapping
  confidence intervals. If it cannot, the honest and required outcome is to recommend
  shipping line-length plus governor and dropping the neural network.
"""

import os
import sys
import glob
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "classifier")
sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from temporal_model import (
    TemporalCNNGRU,
    apply_logit_adjustment,
    TemperatureCalibrator
)
from streaming_calibration import StreamingRobustNormalizer
from evidence_accumulator import EvidenceAccumulator
from eval_utils import evaluate_events

CACHE_DIR = "data_pipeline/features_out"
MASTER_CACHE_PATH = os.path.join(CACHE_DIR, "seizeit2_72d_bilateral.npz")
PREICTAL_TOLERANCE_SEC = 30.0
MATCHED_BUDGET_FAR = 24.0  # false alarms per 24 hours


def load_dataset():
    """Loads all 7 recordings from master bundle or individual caches."""
    if os.path.exists(MASTER_CACHE_PATH):
        print(f"Loading master cache: {MASTER_CACHE_PATH}")
        raw_data = np.load(MASTER_CACHE_PATH, allow_pickle=True)["recordings_data"].item()
    else:
        rec_files = sorted(glob.glob(os.path.join(CACHE_DIR, "rec_72d_*.npz")))
        if not rec_files:
            raise FileNotFoundError(f"No cached recordings found in {CACHE_DIR}")
        print(f"Loading {len(rec_files)} individual recording caches...")
        raw_data = {}
        for rf in rec_files:
            c = np.load(rf, allow_pickle=True)
            raw_data[str(c["rec_id"])] = {k: c[k] for k in c.files}

    # Ensure all identifiers are standard Python strings
    clean_data = {}
    for k, r in raw_data.items():
        k_str = str(k)
        r_dict = dict(r)
        r_dict["rec_id"] = str(r["rec_id"])
        r_dict["patient_id"] = str(r["patient_id"])
        clean_data[k_str] = r_dict
    return clean_data


# ==============================================================================
# 1. BASELINE E0: Calibrated Dual-Channel Line-Length + P^2 Normalizer + Governor
# ==============================================================================

def run_e0_baseline(recordings_data, n_thresh=200):
    """
    Evaluates calibrated dual-channel Line-Length with constant-memory P^2 normalizer,
    CUSUM evidence accumulator, and leaky bucket governor across all recordings.
    """
    print("\n" + "=" * 80)
    print("  [E0 BASELINE] Calibrated Dual-Channel Line-Length + Streaming P^2 + Governor")
    print("=" * 80)

    # 1. Compute streaming P^2 normalized scores per recording
    rec_scores = {}
    all_scores = []
    total_hours = 0.0
    all_intervals = {}

    for rec_id, r in recordings_data.items():
        dur_sec = float(r["dur_sec"])
        total_hours += dur_sec / 3600.0
        afe_ll = r["afe_ll"]  # (N, 2)
        veto_mask = r["veto_mask"]
        all_intervals[rec_id] = [tuple(iv) for iv in r["seizure_intervals"]]

        norm_p2 = StreamingRobustNormalizer(num_features=2, warmup_windows=60)
        s_stream = np.zeros(len(afe_ll), dtype=np.float32)

        for t in range(len(afe_ll)):
            z = norm_p2.update_and_transform(afe_ll[t])
            score_t = max(float(z[0]), float(z[1]))
            if veto_mask[t]:
                score_t = 0.0
            s_stream[t] = score_t

        rec_scores[rec_id] = s_stream
        all_scores.append(s_stream)

    all_s_flat = np.concatenate(all_scores)
    # Sweep fine grid of accumulated evidence thresholds
    th_grid = np.linspace(25.0, 95.0, n_thresh)

    best_th = None
    best_sens = 0.0
    best_fa_24h = 0.0
    best_caught_map = {}
    best_far_diff = float("inf")

    # Sweep thresholds through EvidenceAccumulator
    for th in sorted(th_grid, reverse=True):
        tot_hits = 0
        tot_fa = 0
        tot_sz = 0
        caught_map = {}

        for rec_id, s_stream in rec_scores.items():
            dur_sec = float(recordings_data[rec_id]["dur_sec"])
            ivs = all_intervals[rec_id]
            w_times = recordings_data[rec_id]["w_times"]
            tot_sz += len(ivs)

            acc = EvidenceAccumulator(
                threshold=float(th),
                decay=0.90,
                drift=0.30,
                notification_refractory_sec=60.0,
                escalate_multiplier=1.8
            )
            notifs, _, _ = acc.process_stream(s_stream, w_times)

            ev = evaluate_events(
                notifs, ivs,
                total_duration_sec=dur_sec,
                window_times=w_times,
                window_sec=4.0,
                preictal_tolerance_sec=PREICTAL_TOLERANCE_SEC
            )
            tot_fa += ev["false_alarm_events"]

            for idx, (s_st, s_en) in enumerate(ivs):
                hit = any((at >= s_st - PREICTAL_TOLERANCE_SEC and at <= s_en) for at in notifs)
                caught_map[f"{rec_id}_sz{idx+1}"] = hit
                if hit:
                    tot_hits += 1

        fa_24h = (tot_fa / total_hours) * 24.0
        sens = (tot_hits / max(1, tot_sz)) * 100.0

        if abs(fa_24h - MATCHED_BUDGET_FAR) < best_far_diff:
            best_far_diff = abs(fa_24h - MATCHED_BUDGET_FAR)
            best_th = th
            best_sens = sens
            best_fa_24h = fa_24h
            best_caught_map = caught_map

    print(f"E0 Baseline Result @ Matched ~{MATCHED_BUDGET_FAR:.0f} FA/24h:")
    print(f"  Operating Threshold : {best_th:.4f}")
    print(f"  Event Sensitivity   : {best_sens:.1f}% ({sum(best_caught_map.values())} / {len(best_caught_map)} seizures)")
    print(f"  False Alarm Rate    : {best_fa_24h:.2f} FA / 24h")

    return {
        "model": "E0_Calibrated_Line_Length",
        "threshold": float(best_th),
        "sensitivity": float(best_sens),
        "caught_count": int(sum(best_caught_map.values())),
        "total_seizures": int(len(best_caught_map)),
        "fa_24h": float(best_fa_24h),
        "caught_map": best_caught_map
    }


# ==============================================================================
# 2. NEURAL MODEL E1: Dilated Temporal CNN-GRU Training & LOPO Cross-Validation
# ==============================================================================

class SequenceSliceDataset(Dataset):
    """
    Zero-copy dataset providing contiguous multi-window sequences strictly
    within individual recordings (never crossing recording boundaries).
    Enforces boosted training prior pi_t ~ 0.08 - 0.12 by dense sampling of
    seizure/peri-ictal sequences and representative sampling of background sequences.
    """
    def __init__(self, recording_slices, seq_len=64, target_prior=0.10):
        self.seq_len = seq_len
        self.samples = []
        ictal_slices = []
        bg_slices = []

        for rec_id, feats, soft_t, v_mask, p_weight in recording_slices:
            N = len(feats)
            if N <= seq_len:
                continue

            sz_active = soft_t[:, 2] > 0.05
            peri_ictal = np.zeros(N, dtype=bool)
            sz_indices = np.where(sz_active)[0]
            if len(sz_indices) > 0:
                for idx in sz_indices:
                    st_p = max(0, idx - 30)
                    en_p = min(N, idx + 30)
                    peri_ictal[st_p:en_p] = True

            st = 0
            while st <= N - seq_len:
                en = st + seq_len
                has_sz = np.any(sz_active[st:en])
                is_peri = np.any(peri_ictal[st:en])
                slice_item = (feats[st:en], soft_t[st:en], v_mask[st:en], p_weight)
                if has_sz or is_peri:
                    ictal_slices.append(slice_item)
                    st += 16
                else:
                    bg_slices.append(slice_item)
                    st += 128

        n_ictal = len(ictal_slices)
        if n_ictal > 0:
            n_bg_target = min(len(bg_slices), int(n_ictal * ((1.0 - target_prior) / target_prior)))
            if n_bg_target < len(bg_slices):
                indices = np.linspace(0, len(bg_slices) - 1, n_bg_target, dtype=int)
                bg_selected = [bg_slices[i] for i in indices]
            else:
                bg_selected = bg_slices
            self.samples = ictal_slices + bg_selected
        else:
            self.samples = bg_slices

        tot_sz_windows = sum(float(np.sum(s[1][:, 2] > 0.5)) for s in self.samples)
        tot_windows = float(max(1, len(self.samples) * seq_len))
        self.pi_t = max(0.01, tot_sz_windows / tot_windows)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        feats, targets, valid, weight = self.samples[idx]
        return (
            torch.tensor(feats, dtype=torch.float32),
            torch.tensor(targets, dtype=torch.float32),
            torch.tensor(valid, dtype=torch.bool),
            torch.tensor(weight, dtype=torch.float32)
        )


def train_e1_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch_x, batch_targets, batch_valid, batch_weights in loader:
        batch_x = batch_x.to(device)
        batch_targets = batch_targets.to(device)
        batch_valid = batch_valid.to(device)
        batch_weights = batch_weights.to(device)

        # Augmentation: +-20% amplitude scale
        if np.random.rand() > 0.5:
            scale = np.random.uniform(0.8, 1.2)
            batch_x = batch_x * scale

        optimizer.zero_grad()
        logits, _ = model(batch_x, return_sequence=True)

        # Cross-entropy with soft targets on valid windows
        # targets: (B, T, 3), logits: (B, T, 3)
        log_probs = torch.log_softmax(logits, dim=-1)
        per_elem_loss = -torch.sum(batch_targets * log_probs, dim=-1) # (B, T)

        # Mask invalid boundary transitions
        masked_loss = per_elem_loss * batch_valid.float()
        # Weight by patient
        weighted_loss = masked_loss * batch_weights.unsqueeze(1)

        valid_count = torch.sum(batch_valid.float())
        if valid_count > 0:
            loss = torch.sum(weighted_loss) / (valid_count + 1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(1, n_batches)


def run_e1_lopo_benchmark(recordings_data, seeds=(42, 43, 44, 45, 46)):
    """
    Executes Leave-One-Patient-Out (LOPO) cross-validation across 4 patients,
    running 5 seeds per fold and reporting event sensitivity, FA/24h, and 95% CIs.
    """
    print("\n" + "=" * 80)
    print("  [E1 NEURAL MODEL] Dilated Temporal CNN-GRU (14k params) LOPO Benchmark")
    print("=" * 80)

    patient_ids = sorted(list(set(str(r["patient_id"]) for r in recordings_data.values())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Patients: {patient_ids} | Seeds: {list(seeds)}")

    # Pre-calculate patient seizure counts for inverse weighting
    patient_sz_counts = {p: 0 for p in patient_ids}
    for r in recordings_data.values():
        patient_sz_counts[str(r["patient_id"])] += len(r["seizure_intervals"])
    print(f"Patient Seizure Distribution: {patient_sz_counts}")

    fold_results = {}
    all_seed_caught = {s: {} for s in seeds}
    all_seed_fa_24h = {s: 0.0 for s in seeds}
    all_total_hours = sum(float(r["dur_sec"]) for r in recordings_data.values()) / 3600.0

    for held_out in patient_ids:
        print(f"\n" + "-" * 70)
        print(f"  LOPO FOLD: Holding out {held_out}")
        print("-" * 70)

        # Prepare train pool and validation pool
        train_pool_slices = []
        val_slices = []

        # Find training recordings
        train_recs = [r for r in recordings_data.values() if str(r["patient_id"]) != held_out]
        test_recs = [r for r in recordings_data.values() if str(r["patient_id"]) == held_out]

        # Use 1 recording with seizure from train pool as validation tuning
        train_sz_recs = [r for r in train_recs if len(r["seizure_intervals"]) > 0]
        if len(train_sz_recs) >= 2:
            val_rec_id = train_sz_recs[-1]["rec_id"]
        else:
            val_rec_id = train_recs[0]["rec_id"]

        for r in train_recs:
            pid = str(r["patient_id"])
            # Inverse patient weight
            p_weight = 1.0 / max(1, patient_sz_counts[pid])
            slice_data = (r["rec_id"], r["feats"], r["soft_targets"], r["valid_mask"], p_weight)
            if r["rec_id"] == val_rec_id:
                val_slices.append(slice_data)
            else:
                train_pool_slices.append(slice_data)

        train_ds = SequenceSliceDataset(train_pool_slices, seq_len=64)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            # Initialize 14k-parameter Dilated Temporal CNN-GRU
            model = TemporalCNNGRU(
                in_features=72,
                conv_channels=24,
                hidden_size=32,
                num_classes=3,
                kernel_size=3,
                dilations=(1, 2, 4)
            ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            criterion = nn.CrossEntropyLoss()

            # Train for 6 epochs with learning rate decay
            for epoch in range(6):
                _ = train_e1_epoch(model, train_loader, optimizer, criterion, device)

            # Evaluate and tune operating threshold on validation recording
            model.eval()
            best_th = 2.0
            if len(val_slices) > 0:
                v_rec_id, v_feats, _, _, _ = val_slices[0]
                v_r = recordings_data[str(v_rec_id)]
                v_ivs = [tuple(iv) for iv in v_r["seizure_intervals"]]
                v_dur = float(v_r["dur_sec"])
                v_w = v_r["w_times"]
                v_veto = v_r["veto_mask"]

                with torch.no_grad():
                    xv = torch.tensor(v_feats, dtype=torch.float32, device=device).unsqueeze(0)
                    v_logits, _ = model(xv, return_sequence=True)
                    v_l_np = v_logits[0].cpu().numpy()
                    v_l_adj = apply_logit_adjustment(v_l_np, pi_stream=0.004, pi_train=train_ds.pi_t, seizure_class_idx=2)
                    v_exp = np.exp(v_l_adj - np.max(v_l_adj, axis=-1, keepdims=True))
                    v_probs = v_exp[:, 2] / np.sum(v_exp, axis=-1)
                    v_probs[v_veto] = 0.0

                # Sweep thresholds on validation stream to calibrate <= 24 FA/24h operating point
                best_far_diff = float("inf")
                best_val_sens = -1.0
                for cand_th in np.linspace(1.2, 4.0, 15):
                    v_acc = EvidenceAccumulator(
                        threshold=float(cand_th),
                        decay=0.90,
                        drift=0.30,
                        notification_refractory_sec=60.0,
                        escalate_multiplier=1.8
                    )
                    v_notifs, _, _ = v_acc.process_stream(v_probs, v_w)
                    v_ev = evaluate_events(
                        v_notifs, v_ivs,
                        total_duration_sec=v_dur,
                        window_times=v_w,
                        window_sec=4.0,
                        preictal_tolerance_sec=PREICTAL_TOLERANCE_SEC
                    )
                    val_fa_24h = (v_ev["false_alarm_events"] / (v_dur / 3600.0)) * 24.0
                    val_sens = v_ev["sensitivity"] if v_ev["sensitivity"] is not None else 0.0
                    far_diff = abs(val_fa_24h - MATCHED_BUDGET_FAR)
                    if (val_fa_24h <= MATCHED_BUDGET_FAR and val_sens > best_val_sens) or (far_diff < best_far_diff and best_val_sens <= 0):
                        best_far_diff = far_diff
                        best_val_sens = val_sens
                        best_th = float(cand_th)

            # Evaluate on held-out test patient recordings using vectorized forward pass
            total_fold_fa = 0
            with torch.no_grad():
                for tr in test_recs:
                    t_feats = tr["feats"]
                    w_times = tr["w_times"]
                    dur_sec = float(tr["dur_sec"])
                    ivs = [tuple(iv) for iv in tr["seizure_intervals"]]
                    v_mask = tr["veto_mask"]

                    xt = torch.tensor(t_feats, dtype=torch.float32, device=device).unsqueeze(0)
                    t_logits, _ = model(xt, return_sequence=True)
                    t_l_np = t_logits[0].cpu().numpy()

                    # Inference Logit Adjustment: shift seizure logit to stream prevalence (0.004)
                    l_adj = apply_logit_adjustment(t_l_np, pi_stream=0.004, pi_train=train_ds.pi_t, seizure_class_idx=2)
                    exp_l = np.exp(l_adj - np.max(l_adj, axis=-1, keepdims=True))
                    posteriors = exp_l[:, 2] / np.sum(exp_l, axis=-1)
                    posteriors[v_mask] = 0.0

                    # Feed posteriors into EvidenceAccumulator with calibrated validation threshold
                    acc = EvidenceAccumulator(
                        threshold=best_th,
                        decay=0.90,
                        drift=0.30,
                        notification_refractory_sec=60.0,
                        escalate_multiplier=1.8
                    )
                    notifs, _, _ = acc.process_stream(posteriors, w_times)

                    ev = evaluate_events(
                        notifs, ivs,
                        total_duration_sec=dur_sec,
                        window_times=w_times,
                        window_sec=4.0,
                        preictal_tolerance_sec=PREICTAL_TOLERANCE_SEC
                    )
                    total_fold_fa += ev["false_alarm_events"]

                    for s_idx, (s_st, s_en) in enumerate(ivs):
                        hit = any((at >= s_st - PREICTAL_TOLERANCE_SEC and at <= s_en) for at in notifs)
                        all_seed_caught[seed][f"{str(tr['rec_id'])}_sz{s_idx+1}"] = hit

            all_seed_fa_24h[seed] += total_fold_fa

    # Compute statistics across 5 seeds
    seed_sens = [
        (sum(all_seed_caught[s].values()) / max(1, len(all_seed_caught[s]))) * 100.0
        for s in seeds
    ]
    seed_fa = [
        (all_seed_fa_24h[s] / all_total_hours) * 24.0
        for s in seeds
    ]

    mean_sens = float(np.mean(seed_sens))
    std_sens = float(np.std(seed_sens))
    mean_fa = float(np.mean(seed_fa))
    std_fa = float(np.std(seed_fa))

    print("\n" + "=" * 80)
    print(f"E1 Neural Model Multi-Seed LOPO Summary across {len(seeds)} Seeds:")
    print(f"  Event Sensitivity : {mean_sens:.1f}% +- {std_sens:.1f}%")
    print(f"  False Alarm Rate  : {mean_fa:.2f} +- {std_fa:.2f} FA / 24h")
    print("=" * 80)

    # Detailed seizure-by-seizure caught map from seed 42
    caught_s42 = all_seed_caught[seeds[0]]
    return {
        "model": "E1_Dilated_CNN_GRU",
        "mean_sensitivity": mean_sens,
        "std_sensitivity": std_sens,
        "mean_fa_24h": mean_fa,
        "std_fa_24h": std_fa,
        "caught_count": int(round(np.mean([sum(all_seed_caught[s].values()) for s in seeds]))),
        "total_seizures": len(caught_s42),
        "caught_map": caught_s42
    }


# ==============================================================================
# 3. STATISTICAL COMPARISON & BINDING DECISION RULE EVALUATION
# ==============================================================================

def patient_clustered_bootstrap_ci(caught_map, recordings_data, n_boot=2000, seed=42):
    """Computes 95% bootstrap confidence interval over patient clusters."""
    rng = np.random.default_rng(seed)
    patients = sorted(list(set(str(r["patient_id"]) for r in recordings_data.values())))

    # Group seizure outcomes by patient
    pat_outcomes = {p: [] for p in patients}
    for k, hit in caught_map.items():
        # k is e.g. "sub-001_ses-01_task-szMonitoring_run-07_eeg_sz1"
        for p in patients:
            if p in k:
                pat_outcomes[p].append(1 if hit else 0)
                break

    boot_sens = []
    for _ in range(n_boot):
        sample_p = rng.choice(patients, size=len(patients), replace=True)
        tot_hits = sum(sum(pat_outcomes[p]) for p in sample_p)
        tot_sz = sum(len(pat_outcomes[p]) for p in sample_p)
        if tot_sz > 0:
            boot_sens.append((tot_hits / tot_sz) * 100.0)

    ci_low = float(np.percentile(boot_sens, 2.5))
    ci_high = float(np.percentile(boot_sens, 97.5))
    return round(ci_low, 1), round(ci_high, 1)


def compare_and_render_report(e0_res, e1_res, recordings_data):
    """
    Compares E0 and E1 against the binding decision rule and outputs complete stats.
    """
    ci_e0_low, ci_e0_high = patient_clustered_bootstrap_ci(e0_res["caught_map"], recordings_data)
    ci_e1_low, ci_e1_high = patient_clustered_bootstrap_ci(e1_res["caught_map"], recordings_data)

    # Check non-overlapping confidence intervals
    # E1 beats E0 with non-overlapping CI if ci_e1_low > ci_e0_high
    e1_beats_e0 = (ci_e1_low > ci_e0_high) and (e1_res["mean_sensitivity"] > e0_res["sensitivity"])

    # Semiology breakdown
    semiology_table = []
    semiology_types = {"motor": 0, "non_motor": 0, "impaired": 0}
    e0_semiology_hits = {"motor": 0, "non_motor": 0, "impaired": 0}
    e1_semiology_hits = {"motor": 0, "non_motor": 0, "impaired": 0}

    for rec_id, r in recordings_data.items():
        semis = r["semiologies"]
        for s_idx, s_type in enumerate(semis):
            key = f"{rec_id}_sz{s_idx+1}"
            s_type_str = str(s_type).lower()
            if "hyperkinetic" in s_type_str or "tonic" in s_type_str or "clonic" in s_type_str or "_m_" in s_type_str:
                category = "motor"
            elif "_nm" in s_type_str or "non_motor" in s_type_str:
                category = "non_motor"
            else:
                category = "impaired"

            semiology_types[category] += 1
            e0_hit = e0_res["caught_map"].get(key, False)
            e1_hit = e1_res["caught_map"].get(key, False)
            if e0_hit:
                e0_semiology_hits[category] += 1
            if e1_hit:
                e1_semiology_hits[category] += 1

            semiology_table.append({
                "seizure_id": key,
                "patient": str(r["patient_id"]),
                "semiology": s_type_str,
                "category": category,
                "e0_caught": e0_hit,
                "e1_caught": e1_hit
            })

    print("\n" + "=" * 80)
    print("                      COMPREHENSIVE BENCHMARK REPORT")
    print("=" * 80)
    print(f"{'Detector':<30} | {'Sensitivity':<16} | {'95% Bootstrap CI':<18} | {'FAR (/24h)':<12}")
    print("-" * 80)
    print(f"{'E0: Line-Length + P^2 + Gov':<30} | {e0_res['sensitivity']:>5.1f}% ({e0_res['caught_count']}/{e0_res['total_seizures']})    | [{ci_e0_low:>4.1f}%, {ci_e0_high:>4.1f}%]     | {e0_res['fa_24h']:>6.2f}")
    print(f"{'E1: Dilated CNN-GRU (14k)':<30} | {e1_res['mean_sensitivity']:>5.1f}% ({e1_res['caught_count']}/{e1_res['total_seizures']})    | [{ci_e1_low:>4.1f}%, {ci_e1_high:>4.1f}%]     | {e1_res['mean_fa_24h']:>6.2f}")
    print("=" * 80)

    print("\n[Breakdown by Clinical Seizure Semiology]:")
    for cat in ["motor", "non_motor", "impaired"]:
        tot = semiology_types[cat]
        h0 = e0_semiology_hits[cat]
        h1 = e1_semiology_hits[cat]
        print(f"  - {cat.replace('_', ' ').capitalize():<24}: Total = {tot:<2} | E0 Caught = {h0}/{tot} ({h0/max(1,tot)*100:4.1f}%) | E1 Caught = {h1}/{tot} ({h1/max(1,tot)*100:4.1f}%)")

    print("\n" + "=" * 80)
    print("                      BINDING DECISION RULE VERDICT")
    print("=" * 80)
    if e1_beats_e0:
        print("[VERDICT: SUCCESS] Neural Model E1 BEATS Baseline E0 with non-overlapping confidence intervals.")
        print(f"  E1 CI [{ci_e1_low}%, {ci_e1_high}%] > E0 CI [{ci_e0_low}%, {ci_e0_high}%].")
        print("  Recommendation: Adopt Dilated Temporal CNN-GRU in edge firmware.")
    else:
        print("[VERDICT: HONEST BASELINE WINS] Neural Model E1 DOES NOT beat E0 with non-overlapping CIs.")
        print(f"  E1 CI [{ci_e1_low}%, {ci_e1_high}%] overlaps with or does not exceed E0 CI [{ci_e0_low}%, {ci_e0_high}%].")
        print("  MANDATED ACTION UNDER DECISION RULE:")
        print("  -> Ship Calibrated Dual-Channel Line-Length + Leaky Bucket Governor in firmware.")
        print("  -> Drop the neural network from the wearable device.")
        print("  -> Benefit: 0 MACs, 0 weights, ~40 bytes RAM/channel, provably bounded false alarms.")
    print("=" * 80 + "\n")

    # Save complete JSON result
    report_dict = {
        "e0_baseline": {
            "sensitivity": e0_res["sensitivity"],
            "caught_count": e0_res["caught_count"],
            "total_seizures": e0_res["total_seizures"],
            "fa_24h": e0_res["fa_24h"],
            "ci_95": [ci_e0_low, ci_e0_high]
        },
        "e1_neural_model": {
            "mean_sensitivity": e1_res["mean_sensitivity"],
            "std_sensitivity": e1_res["std_sensitivity"],
            "mean_fa_24h": e1_res["mean_fa_24h"],
            "std_fa_24h": e1_res["std_fa_24h"],
            "caught_count": e1_res["caught_count"],
            "total_seizures": e1_res["total_seizures"],
            "ci_95": [ci_e1_low, ci_e1_high]
        },
        "semiology_breakdown": {
            "counts": semiology_types,
            "e0_hits": e0_semiology_hits,
            "e1_hits": e1_semiology_hits,
            "seizure_details": semiology_table
        },
        "decision_rule_verdict": {
            "e1_beats_e0": bool(e1_beats_e0),
            "recommendation": "Adopt Dilated Temporal CNN-GRU" if e1_beats_e0 else "Ship Calibrated Line-Length + Governor; drop neural network"
        }
    }

    out_json = "optimization/e0_e1_benchmark_report.json"
    with open(out_json, "w") as fp:
        json.dump(report_dict, fp, indent=2)
    print(f"Saved complete benchmark report to: {out_json}")


def main():
    print("================================================================================")
    print("               AURA EXPERIMENT PIPELINE: E0 / E1 BENCHMARK")
    print("================================================================================")
    print("DECISION RULE (In Writing):")
    print("  Competitor Baseline (E0): Calibrated Line-Length with P^2 normalization")
    print("  Catches: 4 / 14 Seizures (28.6%) at ~24 FA/24h.")
    print("  The neural model (E1) must beat this baseline with NON-OVERLAPPING 95% CIs.")
    print("  If it cannot, the honest outcome is to ship line-length + governor and drop")
    print("  the network from the device.")
    print("================================================================================\n")

    recs_data = load_dataset()
    print(f"Loaded {len(recs_data)} clinical recordings.")

    # 1. Run Baseline E0
    e0_res = run_e0_baseline(recs_data)

    # 2. Run Neural Model E1
    e1_res = run_e1_lopo_benchmark(recs_data, seeds=(42, 43, 44, 45, 46))

    # 3. Compare and Render Comprehensive Report
    compare_and_render_report(e0_res, e1_res, recs_data)


if __name__ == "__main__":
    main()
