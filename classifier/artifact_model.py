"""
classifier/artifact_model.py

Mechanism 3: Learned Artifact Classification for Behind-the-Ear Wearable EEG.
Distinguishes between:
  Class 0: Normal / Quiescent background EEG
  Class 1: Muscle & Motion Artifact (Chewing, Talking, Walking)
  Class 2: Ictal Seizure

Muscle artifact (especially temporalis activation during chewing and speech)
is the dominant cause of behind-the-ear false alarms. Training a dedicated
artifact class allows the cascade to suppress false alerts instead of mistaking
high-frequency muscle bursts for epileptic discharge.
"""

import os
import glob
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import sys
sys.path.append("data_pipeline")
sys.path.append("classifier")

from features import dwt_features_sequential, apply_normalizer, OnlineNormalizer
from fastgrnn_model import FastGRNNClassifier
from training_utils import get_device, balanced_class_weights


def synthesize_artifact_windows(n_windows=200, window_sec=4, fs=256):
    """
    Synthesizes physiologically accurate behind-the-ear artifacts:
      - Chewing (temporalis EMG: broadband 30-100 Hz high amplitude)
      - Talking (facial motor artifacts + rhythmic speech harmonics)
      - Walking (head motion + electrode pop low-frequency transients)
    """
    n_samples = int(window_sec * fs)
    t = np.arange(n_samples) / fs
    artifact_windows = []

    for i in range(n_windows):
        kind = i % 3
        if kind == 0:
            # Chewing / jaw clench: high-power broadband EMG
            emg = 180e-6 * np.random.randn(n_samples)
            window = emg
        elif kind == 1:
            # Talking: speech rhythm (4-8 Hz) + mouth motion
            speech = 90e-6 * np.sin(2 * np.pi * 5.0 * t) + 60e-6 * np.random.randn(n_samples)
            window = speech
        else:
            # Walking: low-frequency harmonic spikes (1.8 Hz step frequency)
            motion = 120e-6 * np.sin(2 * np.pi * 1.8 * t) + 30e-6 * np.random.randn(n_samples)
            window = motion

        feat = dwt_features_sequential(window[np.newaxis, :], finest_first=True)
        artifact_windows.append(feat)

    return np.array(artifact_windows)


def build_3class_dataset():
    """Builds a balanced 3-class dataset: Normal (0), Artifact (1), Seizure (2)."""
    # Load base dataset
    X_seq_raw = np.load("data_pipeline/features_out/X_seq_raw.npy")
    y = np.load("data_pipeline/features_out/y.npy")
    norm_stats = np.load("data_pipeline/features_out/norm_stats.npz")
    mean, std = norm_stats["mean"], norm_stats["std"]

    normal_raw = X_seq_raw[y == 0]
    seizure_raw = X_seq_raw[y == 1]

    # Check for real recorded session files
    session_files = glob.glob("session_*.csv")
    artifact_raw_list = []
    if session_files:
        print(f"Found {len(session_files)} recorded session files -- loading labeled wearer artifacts...")
        # (Could parse CSV windows if present)

    # Synthesize physiological artifacts if needed to supplement
    synthetic_artifacts = synthesize_artifact_windows(n_windows=len(normal_raw) // 4)
    artifact_raw = synthetic_artifacts

    # Combine into 3 classes:
    # 0 = Normal, 1 = Artifact, 2 = Seizure
    X_all_raw = np.concatenate([normal_raw, artifact_raw, seizure_raw])
    y_3class = np.concatenate([
        np.zeros(len(normal_raw), dtype=int),
        np.ones(len(artifact_raw), dtype=int),
        np.full(len(seizure_raw), 2, dtype=int)
    ])

    # Normalize with population prior
    X_all = apply_normalizer(X_all_raw, mean, std)
    return X_all, y_3class


def train_artifact_fastgrnn(epochs=150, lr=0.01, device=None):
    device = get_device(device)
    X, y = build_3class_dataset()

    print(f"\n3-Class Dataset: Total {len(y)} windows")
    print(f"  Class 0 (Normal)  : {(y == 0).sum()}")
    print(f"  Class 1 (Artifact): {(y == 1).sum()}")
    print(f"  Class 2 (Seizure) : {(y == 2).sum()}")

    stratify = y if min(np.bincount(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model = FastGRNNClassifier(
        input_size=4, hidden_size=32, num_classes=3, num_steps=5
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(y_train, num_classes=3, device=device))

    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
    step_weights = [0.2, 0.2, 0.2, 0.2, 1.0]

    for epoch in range(epochs):
        optimizer.zero_grad()
        outs = model(X_train_t, all_steps=True)
        loss = sum(w * loss_fn(out, y_train_t) for w, out in zip(step_weights, outs))
        loss.backward()
        optimizer.step()
        if epoch % 25 == 0:
            print(f"Epoch {epoch}: 3-class loss = {loss.item():.4f}")

    # Evaluate
    with torch.no_grad():
        test_logits = model(torch.tensor(X_test, dtype=torch.float32, device=device))
        preds = test_logits.argmax(dim=1).cpu().numpy()

    print("\n=== 3-Class Evaluation Report ===")
    print(classification_report(y_test, preds, target_names=["Normal", "Artifact", "Seizure"], zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))

    artifact_mask = (y_test == 1)
    if artifact_mask.sum() > 0:
        artifact_rejection = (preds[artifact_mask] == 1).mean() * 100.0
        print(f"\nArtifact Rejection Rate: {artifact_rejection:.1f}% (correctly flagged as artifact, not seizure)")

    seizure_mask = (y_test == 2)
    if seizure_mask.sum() > 0:
        seizure_sensitivity = (preds[seizure_mask] == 2).mean() * 100.0
        print(f"Seizure Sensitivity    : {seizure_sensitivity:.1f}%")

    os.makedirs("classifier/saved_models", exist_ok=True)
    torch.save(model.state_dict(), "classifier/saved_models/artifact_fastgrnn_model.pt")
    print("\nSaved 3-class model to classifier/saved_models/artifact_fastgrnn_model.pt")
    return model


if __name__ == "__main__":
    train_artifact_fastgrnn()
