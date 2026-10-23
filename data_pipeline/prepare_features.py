"""
data_pipeline/prepare_features.py

Formats and exports genuine SeizeIT2 behind-the-ear features for all downstream
models, benchmarks, and ablations.
"""

import os
import numpy as np
from features import fit_normalizer, apply_normalizer, OnlineNormalizer


def main():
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

        # Subsample background windows per recording to keep memory footprint bounded
        # while preserving ALL seizure windows and ample continuous baseline
        for rec in np.unique(g_p):
            rec_mask = (g_p == rec)
            X_rec = X_p[rec_mask]
            y_rec = y_p[rec_mask]

            seiz_idx = np.where(y_rec == 1)[0]
            norm_idx = np.where(y_rec == 0)[0]

            # Sample up to 6,000 normal windows per recording for balanced multi-hour training/testing
            if len(norm_idx) > 6000:
                # Keep continuous chunk to preserve realistic temporal autocorrelation for normalizer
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

    print(f"\nFinal Consolidated SeizeIT2 Dataset:")
    print(f"  Total Windows  : {len(y_all)}")
    print(f"  Seizure Windows: {int(np.sum(y_all == 1))} ({np.mean(y_all == 1)*100:.2f}%)")
    print(f"  Recordings     : {list(np.unique(g_all))}")

    # Compute normalization statistics
    mean, std = fit_normalizer(X_all)
    X_norm = apply_normalizer(X_all, mean, std)

    # Online normalized features
    online_norm = OnlineNormalizer(mean, std)
    X_online = online_norm.transform_sequence(X_all)

    # Flat features for tree / baseline models
    X_flat = X_norm.reshape(X_norm.shape[0], -1)

    # Save all standard arrays
    np.save(os.path.join(feat_dir, "X_seq_raw.npy"), X_all)
    np.save(os.path.join(feat_dir, "X_seq.npy"), X_norm)
    np.save(os.path.join(feat_dir, "X_seq_online.npy"), X_online)
    np.save(os.path.join(feat_dir, "X_flat.npy"), X_flat)
    np.save(os.path.join(feat_dir, "y.npy"), y_all)
    np.save(os.path.join(feat_dir, "groups.npy"), g_all)
    np.savez(os.path.join(feat_dir, "norm_stats.npz"), mean=mean, std=std)

    print(f"\nSaved consolidated SeizeIT2 features to '{feat_dir}/'.")


if __name__ == "__main__":
    main()
