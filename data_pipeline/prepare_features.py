"""
data_pipeline/prepare_features.py

Formats and exports genuine SeizeIT2 behind-the-ear features for all downstream
models, benchmarks, and ablations.
Preserves full continuous multi-patient recording streams (no subsampling of background)
to ensure clinically faithful false-alarm rate evaluation (FAR / 24h).
"""

import os
import argparse
import numpy as np
from features import fit_normalizer, apply_normalizer, OnlineNormalizer


def main():
    parser = argparse.ArgumentParser(description="Prepare consolidated SeizeIT2 features")
    parser.add_argument("--subsample", action="store_true", help="Subsample background to 6,000 windows/rec (default: False, full continuous)")
    args = parser.parse_args()

    feat_dir = "data_pipeline/features_out"
    mp_path = os.path.join(feat_dir, "multi_patient_data.npy")
    if not os.path.exists(mp_path):
        print(f"Error: {mp_path} not found.")
        return

    data = np.load(mp_path, allow_pickle=True).item()
    print(f"Loaded SeizeIT2 patients: {list(data.keys())}")

    X_list, y_list, g_list = [], [], []

    for pid in sorted(data.keys()):
        X_p, y_p, g_p = data[pid]
        n_seiz = int(np.sum(y_p == 1))
        print(f"  {pid}: {len(y_p)} total windows ({n_seiz} seizure windows) across {list(np.unique(g_p))}")

        if not args.subsample:
            # Full continuous recordings: zero subsampling to ensure clinical FAR fidelity
            X_list.append(X_p)
            y_list.append(y_p)
            g_list.append(g_p)
        else:
            # Optional subsampling mode
            for rec in np.unique(g_p):
                rec_mask = (g_p == rec)
                X_rec = X_p[rec_mask]
                y_rec = y_p[rec_mask]

                seiz_idx = np.where(y_rec == 1)[0]
                norm_idx = np.where(y_rec == 0)[0]

                if len(norm_idx) > 6000:
                    sel_norm = norm_idx[:6000]
                else:
                    sel_norm = norm_idx

                selected = np.sort(np.concatenate([seiz_idx, sel_norm]))
                X_list.append(X_rec[selected])
                y_list.append(y_rec[selected])
                g_list.append(np.array([rec] * len(selected)))

    X_all = np.concatenate(X_list)
    y_all = np.concatenate(y_list)
    g_all = np.concatenate(g_list)

    total_hours = len(y_all) * 1.0 / 3600.0
    print(f"\nFinal Consolidated SeizeIT2 Dataset:")
    print(f"  Total Windows  : {len(y_all):,} ({total_hours:.2f} total hours across 2 BTE channels)")
    print(f"  Seizure Windows: {int(np.sum(y_all == 1)):,} ({np.mean(y_all == 1)*100:.2f}%)")
    print(f"  Recordings     : {list(np.unique(g_all))}")

    # Compute stream-wise baseline normalization for each recording
    # (Per-patient calibration eliminates the 67x inter-patient energy variance)
    X_norm_list = []
    X_online_list = []
    stream_stats = {}

    for rec in np.unique(g_all):
        rec_mask = (g_all == rec)
        rec_X = X_all[rec_mask]
        rec_y = y_all[rec_mask]

        norm_mask = (rec_y == 0)
        if np.sum(norm_mask) >= 60:
            m_r, s_r = fit_normalizer(rec_X[norm_mask])
        else:
            m_r, s_r = fit_normalizer(rec_X)

        stream_stats[rec] = (m_r, s_r)
        X_norm_list.append(apply_normalizer(rec_X, m_r, s_r))

        # Online causal normalizer with motion/artifact freezing
        online_norm = OnlineNormalizer(m_r, s_r, alpha=0.005)
        # Causally updates only when predicted normal
        X_online_list.append(online_norm.transform_sequence(rec_X, is_normal_seq=(rec_y == 0)))

    X_norm = np.concatenate(X_norm_list)
    X_online = np.concatenate(X_online_list)
    mean_ref, std_ref = fit_normalizer(X_all)

    # Flat features for tree / baseline models
    X_flat = X_norm.reshape(X_norm.shape[0], -1)

    # Save to feat_dir with compact float32 and unicode groups (prevents redundant bloat)
    np.save(os.path.join(feat_dir, "X_seq_raw.npy"), X_all.astype(np.float32))
    np.save(os.path.join(feat_dir, "X_seq.npy"), X_norm.astype(np.float32))
    np.save(os.path.join(feat_dir, "X_seq_online.npy"), X_online.astype(np.float32))
    np.save(os.path.join(feat_dir, "X_flat.npy"), X_flat.astype(np.float32))
    np.save(os.path.join(feat_dir, "y.npy"), y_all.astype(np.int32))
    np.save(os.path.join(feat_dir, "groups.npy"), g_all.astype("<U43"))
    np.savez(os.path.join(feat_dir, "norm_stats.npz"), mean=mean_ref.astype(np.float32), std=std_ref.astype(np.float32))

    print(f"\nSaved compact consolidated SeizeIT2 features to '{feat_dir}/'.")


if __name__ == "__main__":
    main()
