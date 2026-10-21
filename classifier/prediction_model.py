"""
classifier/prediction_model.py

Trains a 3-class FastGRNN: interictal / ictal / preictal. Reuses the same
FastGRNNCell architecture and causal, no-lookahead constraint as
fastgrnn_model.py -- a model that could see future samples would trivially
"predict" seizures by cheating, so this must stay causal.

Preictal windows are rare (only ~preictal_minutes per seizure, out of an
hours-long recording), so class weighting is built in -- without it, the
model will likely just learn to always predict "interictal" and still
score high accuracy while being useless.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from fastgrnn_model import FastGRNNClassifier  # same architecture, reused
try:
    from training_utils import get_device
except ImportError:
    from classifier.training_utils import get_device


def compute_class_weights(y, device=None):
    """Inverse-frequency weighting so rare preictal windows aren't ignored."""
    class_counts = np.bincount(y, minlength=3).astype(float)
    class_counts[class_counts == 0] = 1  # avoid divide-by-zero for missing classes
    weights = 1.0 / class_counts
    weights = weights / weights.sum() * 3
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_prediction_model(X, y, hidden_size=32, epochs=25, lr=0.001, device=None):
    device = get_device(device)
    stratify = y if len(np.unique(y)) > 1 and min(np.bincount(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model = FastGRNNClassifier(input_size=X.shape[2], hidden_size=hidden_size, num_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    class_weights = compute_class_weights(y_train, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    print("Class weights (interictal, ictal, preictal):", class_weights.tolist())

    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)

    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = loss_fn(out, y_train_t)
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0:
            print(f"Epoch {epoch}: loss = {loss.item():.4f}")

    return model, X_test, y_test


def evaluate_prediction(model, X_test, y_test, device=None):
    if device is None:
        device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()

    print(classification_report(
        y_test, preds, target_names=["interictal", "ictal", "preictal"],
        zero_division=0, labels=[0, 1, 2]
    ))
    print("Confusion matrix (rows=true, cols=predicted):")
    print(confusion_matrix(y_test, preds, labels=[0, 1, 2]))

    # The number that actually matters for "prediction": did we catch the
    # preictal window before the seizure happened?
    preictal_mask = y_test == 2
    if preictal_mask.sum() > 0:
        preictal_recall = (preds[preictal_mask] == 2).mean()
        print(f"\nPreictal recall (early-warning catch rate): {preictal_recall:.3f}")
    else:
        print("\nNo preictal windows in this test split -- need more seizure")
        print("examples (more patient files) before this number means anything.")
    return preds


if __name__ == "__main__":
    device = get_device()
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    X = np.load("data_pipeline/features_out/X_seq_3class.npy")
    y = np.load("data_pipeline/features_out/y_3class.npy")

    print("Class balance -- interictal:", int((y == 0).sum()),
          "| ictal:", int((y == 1).sum()),
          "| preictal:", int((y == 2).sum()))

    if (y == 2).sum() < 5:
        print("\nWARNING: fewer than 5 preictal windows total. Results will be")
        print("noisy/unreliable. Add more patient files to preictal_labeling.py")
        print("before trusting the preictal recall number.")

    model, X_test, y_test = train_prediction_model(X, y, device=device)
    evaluate_prediction(model, X_test, y_test, device=device)

    os.makedirs("classifier/saved_models", exist_ok=True)
    torch.save(model.state_dict(), "classifier/saved_models/prediction_model.pt")
    print("Saved to classifier/saved_models/prediction_model.pt")
