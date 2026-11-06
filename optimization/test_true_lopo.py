"""
optimization/test_true_lopo.py

Strict, Leak-Free Leave-One-Patient-Out (LOPO) Benchmark:
- Threshold calibrated STRICTLY on training patients (never seeing test patient data).
- Matched target budget: <= 24.0 FA/24h on training pool.
- Circular-shift null test (200 random permutations) for statistical chance verification.
- Compares:
  1. E0_Persistence: Pure consecutive persistence (firmware baseline)
  2. E0_CUSUM: Leaky CUSUM Evidence Accumulator
  3. E1_Temporal_CNN_GRU: Dilated Temporal CNN-GRU in LLR domain
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "classifier")
sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from temporal_model import TemporalCNNGRU, apply_logit_adjustment
from streaming_calibration import StreamingRobustNormalizer
from evidence_accumulator import EvidenceAccumulator
from eval_utils import evaluate_events, compute_alarms

MASTER_CACHE = "data_pipeline/features_out/seizeit2_72d_bilateral.npz"
TARGET_FA_BUDGET = 24.0 # FA / 24h


def load_data():
    raw = np.load(MASTER_CACHE, allow_pickle=True)["recordings_data"].item()
    clean = {}
    for k, r in raw.items():
        clean[str(k)] = {
            "rec_id": str(r["rec_id"]),
            "patient_id": str(r["patient_id"]),
            "feats": r["feats"].astype(np.float32),
            "w_times": r["w_times"].astype(np.float64),
            "dur_sec": float(r["dur_sec"]),
            "seizure_intervals": [tuple(iv) for iv in r["seizure_intervals"]],
            "semiologies": list(r["semiologies"]),
            "veto_mask": r["veto_mask"].astype(bool),
            "afe_ll": r["afe_ll"].astype(np.float32),
            "soft_targets": r["soft_targets"].astype(np.float32),
            "valid_mask": r["valid_mask"].astype(bool)
        }
    return clean


def compute_p2_scores(recs):
    """Computes streaming P^2 normalized line-length z-scores per recording."""
    p2_scores = {}
    for rec_id, r in recs.items():
        norm = StreamingRobustNormalizer(num_features=2, warmup_windows=60)
        afe_ll = r["afe_ll"]
        veto = r["veto_mask"]
        s = np.zeros(len(afe_ll), dtype=np.float32)
        for t in range(len(afe_ll)):
            z = norm.update_and_transform(afe_ll[t])
            val = max(float(z[0]), float(z[1]))
            if veto[t]:
                val = 0.0
            s[t] = val
        p2_scores[rec_id] = s
    return p2_scores


def evaluate_recording(notifs, ivs, dur_sec, preictal_tol=30.0):
    """Matches causal notifications to seizure intervals."""
    total_hours = dur_sec / 3600.0
    ev = evaluate_events(
        notifs, ivs,
        total_duration_sec=dur_sec,
        preictal_tolerance_sec=preictal_tol
    )
    hits = 0
    for st, en in ivs:
        if any(st - preictal_tol <= at <= en for at in notifs):
            hits += 1
    fa = ev["false_alarm_events"]
    return hits, len(ivs), fa, total_hours


def run_e0_cusum_lopo(recs, p2_scores):
    """
    Strict LOPO for E0 CUSUM:
    Threshold chosen on training patients to achieve <= 24 FA/24h,
    then tested on held-out patient.
    """
    patients = sorted(list(set(r["patient_id"] for r in recs.values())))
    th_grid = np.linspace(20.0, 95.0, 76)

    fold_results = {}
    total_test_hits = 0
    total_test_sz = 0
    total_test_fa = 0
    total_test_hours = 0.0

    all_test_caught_map = {}
    all_notifs_by_rec = {}

    for held_out in patients:
        train_recs = [r for r in recs.values() if r["patient_id"] != held_out]
        test_recs = [r for r in recs.values() if r["patient_id"] == held_out]

        # 1. Sweep threshold on training recordings ONLY
        valid_candidates = []
        all_candidates = []

        for th in th_grid:
            tr_hits, tr_sz, tr_fa, tr_h = 0, 0, 0, 0.0
            for r in train_recs:
                rid = r["rec_id"]
                s = p2_scores[rid]
                acc = EvidenceAccumulator(threshold=float(th), decay=0.90, drift=0.30)
                notifs, _, _ = acc.process_stream(s, r["w_times"])
                h, sz, fa, dur_h = evaluate_recording(notifs, r["seizure_intervals"], r["dur_sec"])
                tr_hits += h
                tr_sz += sz
                tr_fa += fa
                tr_h += dur_h

            tr_far = (tr_fa / max(0.001, tr_h)) * 24.0
            cand = {"th": float(th), "far": tr_far, "hits": tr_hits}
            all_candidates.append(cand)
            if tr_far <= TARGET_FA_BUDGET:
                valid_candidates.append(cand)

        # Select candidate: maximize hits among valid (far <= 24.0), tie-break lowest far
        if len(valid_candidates) > 0:
            valid_candidates.sort(key=lambda c: (-c["hits"], c["far"]))
            best_th = valid_candidates[0]["th"]
        else:
            all_candidates.sort(key=lambda c: c["far"])
            best_th = all_candidates[0]["th"]

        # 2. Evaluate selected best_th on held-out test patient
        t_hits, t_sz, t_fa, t_h = 0, 0, 0, 0.0
        for r in test_recs:
            rid = r["rec_id"]
            s = p2_scores[rid]
            acc = EvidenceAccumulator(threshold=float(best_th), decay=0.90, drift=0.30)
            notifs, _, _ = acc.process_stream(s, r["w_times"])
            all_notifs_by_rec[rid] = notifs
            h, sz, fa, dur_h = evaluate_recording(notifs, r["seizure_intervals"], r["dur_sec"])
            t_hits += h
            t_sz += sz
            t_fa += fa
            t_h += dur_h

            for s_idx, (st, en) in enumerate(r["seizure_intervals"]):
                key = f"{rid}_sz{s_idx+1}"
                hit = any(st - 30.0 <= at <= en for at in notifs)
                all_test_caught_map[key] = hit

        test_sens = (t_hits / max(1, t_sz)) * 100.0 if t_sz > 0 else None
        test_far = (t_fa / max(0.001, t_h)) * 24.0

        fold_results[held_out] = {
            "selected_threshold": float(best_th),
            "test_hits": t_hits,
            "test_sz": t_sz,
            "test_sensitivity": test_sens,
            "test_fa": t_fa,
            "test_hours": t_h,
            "test_fa_24h": test_far
        }

        total_test_hits += t_hits
        total_test_sz += t_sz
        total_test_fa += t_fa
        total_test_hours += t_h

    overall_sens = (total_test_hits / max(1, total_test_sz)) * 100.0
    overall_far = (total_test_fa / max(0.001, total_test_hours)) * 24.0

    return {
        "model": "E0_CUSUM_LOPO",
        "overall_sensitivity": overall_sens,
        "caught_count": total_test_hits,
        "total_seizures": total_test_sz,
        "overall_fa_24h": overall_far,
        "fold_results": fold_results,
        "caught_map": all_test_caught_map,
        "notifs_by_rec": all_notifs_by_rec
    }


def run_e0_persistence_lopo(recs, p2_scores):
    """
    Strict LOPO for E0 Pure Persistence (Legacy Firmware):
    Requires s_t >= threshold for 6 consecutive strides (6s raise persist),
    20s clear persist, 60s refractory.
    """
    patients = sorted(list(set(r["patient_id"] for r in recs.values())))
    th_grid = np.linspace(1.5, 8.0, 66)

    fold_results = {}
    total_test_hits = 0
    total_test_sz = 0
    total_test_fa = 0
    total_test_hours = 0.0

    all_test_caught_map = {}
    all_notifs_by_rec = {}

    for held_out in patients:
        train_recs = [r for r in recs.values() if r["patient_id"] != held_out]
        test_recs = [r for r in recs.values() if r["patient_id"] == held_out]

        # 1. Sweep threshold on training recordings ONLY
        valid_candidates = []
        all_candidates = []

        for th in th_grid:
            tr_hits, tr_sz, tr_fa, tr_h = 0, 0, 0, 0.0
            for r in train_recs:
                rid = r["rec_id"]
                s = p2_scores[rid]
                preds = (s >= th).astype(int)
                alarm_times, _ = compute_alarms(
                    preds, r["w_times"], window_sec=4.0,
                    raise_persist_sec=6.0, clear_persist_sec=20.0, refractory_sec=60.0
                )
                h, sz, fa, dur_h = evaluate_recording(alarm_times, r["seizure_intervals"], r["dur_sec"])
                tr_hits += h
                tr_sz += sz
                tr_fa += fa
                tr_h += dur_h

            tr_far = (tr_fa / max(0.001, tr_h)) * 24.0
            cand = {"th": float(th), "far": tr_far, "hits": tr_hits}
            all_candidates.append(cand)
            if tr_far <= TARGET_FA_BUDGET:
                valid_candidates.append(cand)

        # Select candidate: maximize hits among valid (far <= 24.0), tie-break lowest far
        if len(valid_candidates) > 0:
            valid_candidates.sort(key=lambda c: (-c["hits"], c["far"]))
            best_th = valid_candidates[0]["th"]
        else:
            all_candidates.sort(key=lambda c: c["far"])
            best_th = all_candidates[0]["th"]

        # 2. Evaluate on held-out test patient
        t_hits, t_sz, t_fa, t_h = 0, 0, 0, 0.0
        for r in test_recs:
            rid = r["rec_id"]
            s = p2_scores[rid]
            preds = (s >= best_th).astype(int)
            alarm_times, _ = compute_alarms(
                preds, r["w_times"], window_sec=4.0,
                raise_persist_sec=6.0, clear_persist_sec=20.0, refractory_sec=60.0
            )
            all_notifs_by_rec[rid] = alarm_times
            h, sz, fa, dur_h = evaluate_recording(alarm_times, r["seizure_intervals"], r["dur_sec"])
            t_hits += h
            t_sz += sz
            t_fa += fa
            t_h += dur_h

            for s_idx, (st, en) in enumerate(r["seizure_intervals"]):
                key = f"{rid}_sz{s_idx+1}"
                hit = any(st - 30.0 <= at <= en for at in alarm_times)
                all_test_caught_map[key] = hit

        test_sens = (t_hits / max(1, t_sz)) * 100.0 if t_sz > 0 else None
        test_far = (t_fa / max(0.001, t_h)) * 24.0

        fold_results[held_out] = {
            "selected_threshold": float(best_th),
            "test_hits": t_hits,
            "test_sz": t_sz,
            "test_sensitivity": test_sens,
            "test_fa": t_fa,
            "test_hours": t_h,
            "test_fa_24h": test_far
        }

        total_test_hits += t_hits
        total_test_sz += t_sz
        total_test_fa += t_fa
        total_test_hours += t_h

    overall_sens = (total_test_hits / max(1, total_test_sz)) * 100.0
    overall_far = (total_test_fa / max(0.001, total_test_hours)) * 24.0

    return {
        "model": "E0_Persistence_LOPO",
        "overall_sensitivity": overall_sens,
        "caught_count": total_test_hits,
        "total_seizures": total_test_sz,
        "overall_fa_24h": overall_far,
        "fold_results": fold_results,
        "caught_map": all_test_caught_map,
        "notifs_by_rec": all_notifs_by_rec
    }


class SequenceSliceDataset(Dataset):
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
                    peri_ictal[max(0, idx - 30):min(N, idx + 30)] = True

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

        if np.random.rand() > 0.5:
            scale = np.random.uniform(0.8, 1.2)
            batch_x = batch_x * scale

        optimizer.zero_grad()
        logits, _ = model(batch_x, return_sequence=True)
        log_probs = torch.log_softmax(logits, dim=-1)
        per_elem_loss = -torch.sum(batch_targets * log_probs, dim=-1)
        masked_loss = per_elem_loss * batch_valid.float()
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


def run_e1_llr_lopo(recs, seed=42):
    """
    Strict LOPO for E1 Temporal CNN-GRU evaluated in LLR domain:
    LLR_t = raw_logit_2 - log(pi_t / (1 - pi_t)).
    Threshold calibrated strictly on training pool to satisfy <= 24 FA/24h.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    patients = sorted(list(set(r["patient_id"] for r in recs.values())))

    patient_sz_counts = {p: 0 for p in patients}
    for r in recs.values():
        patient_sz_counts[r["patient_id"]] += len(r["seizure_intervals"])

    th_grid = np.linspace(2.0, 30.0, 57)
    fold_results = {}
    total_test_hits = 0
    total_test_sz = 0
    total_test_fa = 0
    total_test_hours = 0.0
    all_test_caught_map = {}
    all_notifs_by_rec = {}

    for held_out in patients:
        train_recs = [r for r in recs.values() if r["patient_id"] != held_out]
        test_recs = [r for r in recs.values() if r["patient_id"] == held_out]

        # 1. Prepare train dataset
        train_slices = []
        for r in train_recs:
            pid = r["patient_id"]
            p_weight = 1.0 / max(1, patient_sz_counts[pid])
            train_slices.append((r["rec_id"], r["feats"], r["soft_targets"], r["valid_mask"], p_weight))

        train_ds = SequenceSliceDataset(train_slices, seq_len=64)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

        # 2. Train model
        model = TemporalCNNGRU(in_features=72, conv_channels=24, hidden_size=32, num_classes=3, kernel_size=3, dilations=(1, 2, 4)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(6):
            _ = train_e1_epoch(model, train_loader, optimizer, criterion, device)

        model.eval()

        # 3. Compute LLR streams for all training recordings
        train_llr = {}
        log_odds_t = np.log(train_ds.pi_t / (1.0 - train_ds.pi_t))
        with torch.no_grad():
            for r in train_recs:
                rid = r["rec_id"]
                xt = torch.tensor(r["feats"], dtype=torch.float32).unsqueeze(0)
                logits, _ = model(xt, return_sequence=True)
                # LLR relative to training prior
                llr = logits[0, :, 2].numpy() - log_odds_t
                # Zero out vetoes
                llr[r["veto_mask"]] = -10.0
                train_llr[rid] = llr

        # 4. Sweep threshold on training pool to select operating point <= 24 FA/24h
        valid_candidates = []
        all_candidates = []
        for th in th_grid:
            tr_hits, tr_sz, tr_fa, tr_h = 0, 0, 0, 0.0
            for r in train_recs:
                rid = r["rec_id"]
                acc = EvidenceAccumulator(threshold=float(th), decay=0.90, drift=0.30)
                notifs, _, _ = acc.process_stream(train_llr[rid], r["w_times"])
                h, sz, fa, dur_h = evaluate_recording(notifs, r["seizure_intervals"], r["dur_sec"])
                tr_hits += h
                tr_sz += sz
                tr_fa += fa
                tr_h += dur_h

            tr_far = (tr_fa / max(0.001, tr_h)) * 24.0
            cand = {"th": float(th), "far": tr_far, "hits": tr_hits}
            all_candidates.append(cand)
            if tr_far <= TARGET_FA_BUDGET:
                valid_candidates.append(cand)

        if len(valid_candidates) > 0:
            valid_candidates.sort(key=lambda c: (-c["hits"], c["far"]))
            best_th = valid_candidates[0]["th"]
        else:
            all_candidates.sort(key=lambda c: c["far"])
            best_th = all_candidates[0]["th"]

        # 5. Evaluate on held-out test patient
        t_hits, t_sz, t_fa, t_h = 0, 0, 0, 0.0
        with torch.no_grad():
            for r in test_recs:
                rid = r["rec_id"]
                xt = torch.tensor(r["feats"], dtype=torch.float32).unsqueeze(0)
                logits, _ = model(xt, return_sequence=True)
                llr = logits[0, :, 2].numpy() - log_odds_t
                llr[r["veto_mask"]] = -10.0

                acc = EvidenceAccumulator(threshold=float(best_th), decay=0.90, drift=0.30)
                notifs, _, _ = acc.process_stream(llr, r["w_times"])
                all_notifs_by_rec[rid] = notifs
                h, sz, fa, dur_h = evaluate_recording(notifs, r["seizure_intervals"], r["dur_sec"])
                t_hits += h
                t_sz += sz
                t_fa += fa
                t_h += dur_h

                for s_idx, (st, en) in enumerate(r["seizure_intervals"]):
                    key = f"{rid}_sz{s_idx+1}"
                    hit = any(st - 30.0 <= at <= en for at in notifs)
                    all_test_caught_map[key] = hit

        test_sens = (t_hits / max(1, t_sz)) * 100.0 if t_sz > 0 else None
        test_far = (t_fa / max(0.001, t_h)) * 24.0

        fold_results[held_out] = {
            "selected_threshold": float(best_th),
            "test_hits": t_hits,
            "test_sz": t_sz,
            "test_sensitivity": test_sens,
            "test_fa": t_fa,
            "test_hours": t_h,
            "test_fa_24h": test_far
        }

        total_test_hits += t_hits
        total_test_sz += t_sz
        total_test_fa += t_fa
        total_test_hours += t_h

    overall_sens = (total_test_hits / max(1, total_test_sz)) * 100.0
    overall_far = (total_test_fa / max(0.001, total_test_hours)) * 24.0

    return {
        "model": "E1_Temporal_CNN_GRU_LOPO",
        "overall_sensitivity": overall_sens,
        "caught_count": total_test_hits,
        "total_seizures": total_test_sz,
        "overall_fa_24h": overall_far,
        "fold_results": fold_results,
        "caught_map": all_test_caught_map,
        "notifs_by_rec": all_notifs_by_rec
    }


def compute_circular_shift_null(notifs_by_rec, recs, n_shifts=200, seed=42):
    """Computes circular-shift null distribution across recordings."""
    rng = np.random.default_rng(seed)
    total_actual_sz = sum(len(r["seizure_intervals"]) for r in recs.values())

    null_hits_list = []
    for _ in range(n_shifts):
        shift_hits = 0
        for rid, r in recs.items():
            ivs = r["seizure_intervals"]
            dur = r["dur_sec"]
            notifs = notifs_by_rec.get(rid, [])
            if len(ivs) == 0 or dur < 600.0:
                continue

            tau = rng.uniform(300.0, dur - 300.0)
            for st, en in ivs:
                sz_len = en - st
                s_shift = (st + tau) % dur
                e_shift = s_shift + sz_len
                # Check alarm hit
                hit = any(s_shift - 30.0 <= at <= e_shift for at in notifs)
                if hit:
                    shift_hits += 1
        null_hits_list.append(shift_hits)

    mean_null_hits = float(np.mean(null_hits_list))
    mean_null_sens = (mean_null_hits / max(1, total_actual_sz)) * 100.0
    return mean_null_sens, null_hits_list


def main():
    print("=" * 80)
    print("  STRICT LEAK-FREE LOPO CROSS-VALIDATION BENCHMARK (E0_Persistence & E0_CUSUM)")
    print("=" * 80)

    recs = load_data()
    print(f"Loaded {len(recs)} recordings across 4 patients.")
    p2_scores = compute_p2_scores(recs)

    # 1. Run E0 Persistence LOPO
    print("\n--- Running E0 Pure Persistence (Legacy Firmware Alarm Logic) LOPO ---")
    res_pers = run_e0_persistence_lopo(recs, p2_scores)
    print(f"E0 Persistence LOPO: {res_pers['caught_count']}/{res_pers['total_seizures']} ({res_pers['overall_sensitivity']:.1f}%) @ {res_pers['overall_fa_24h']:.2f} FA/24h")
    for p, fold in res_pers["fold_results"].items():
        print(f"  Hold-out {p}: Th={fold['selected_threshold']:.2f} | Hits={fold['test_hits']}/{fold['test_sz']} | FA/24h={fold['test_fa_24h']:.2f}")

    # Null test for E0 Persistence
    null_sens_p, _ = compute_circular_shift_null(res_pers["notifs_by_rec"], recs)
    print(f"  -> Circular-Shift Null Chance Sensitivity: {null_sens_p:.1f}%")

    # 2. Run E0 CUSUM LOPO
    print("\n--- Running E0 CUSUM Accumulator (Honest Leak-Free LOPO) ---")
    res_cusum = run_e0_cusum_lopo(recs, p2_scores)
    print(f"E0 CUSUM LOPO: {res_cusum['caught_count']}/{res_cusum['total_seizures']} ({res_cusum['overall_sensitivity']:.1f}%) @ {res_cusum['overall_fa_24h']:.2f} FA/24h")
    for p, fold in res_cusum["fold_results"].items():
        print(f"  Hold-out {p}: Th={fold['selected_threshold']:.2f} | Hits={fold['test_hits']}/{fold['test_sz']} | FA/24h={fold['test_fa_24h']:.2f}")

    # Null test for E0 CUSUM
    null_sens_c, _ = compute_circular_shift_null(res_cusum["notifs_by_rec"], recs)
    print(f"  -> Circular-Shift Null Chance Sensitivity: {null_sens_c:.1f}%")

    # 3. Run E1 Temporal CNN-GRU LLR LOPO
    print("\n--- Running E1 Temporal CNN-GRU (LLR Domain, Leak-Free LOPO) ---")
    res_e1 = run_e1_llr_lopo(recs)
    print(f"E1 Neural Model LOPO: {res_e1['caught_count']}/{res_e1['total_seizures']} ({res_e1['overall_sensitivity']:.1f}%) @ {res_e1['overall_fa_24h']:.2f} FA/24h")
    for p, fold in res_e1["fold_results"].items():
        print(f"  Hold-out {p}: Th={fold['selected_threshold']:.2f} | Hits={fold['test_hits']}/{fold['test_sz']} | FA/24h={fold['test_fa_24h']:.2f}")

    null_sens_e1, _ = compute_circular_shift_null(res_e1["notifs_by_rec"], recs)
    print(f"  -> Circular-Shift Null Chance Sensitivity: {null_sens_e1:.1f}%")


if __name__ == "__main__":
    main()
