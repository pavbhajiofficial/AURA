"""
optimization/calibration.py

Temperature scaling: a small, well-established technique that makes a
model's confidence scores actually mean what they claim to. Without
this, a model might say "90% confident" and be right only 60% of the
time -- fine for a leaderboard number, not fine for a device making a
probabilistic claim someone might act on.

This is separate from wake-gate/compute-gating -- it's about output
reliability, not which computations get skipped -- so it doesn't touch
the e-Glass overlap at all.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class TemperatureScaler(nn.Module):
    """Wraps a trained model; learns one scalar 'temperature' that reshapes
    output confidence without changing which class wins."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x):
        logits = self.model(x)
        return logits / self.temperature

    def fit(self, X_val, y_val, lr=0.01, max_iter=50):
        """Fit temperature on a VALIDATION set, separate from your test set."""
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.long)

        with torch.no_grad():
            logits = self.model(X_val_t)

        optimizer = optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        loss_fn = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            loss = loss_fn(logits / self.temperature, y_val_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        print(f"Fitted temperature: {self.temperature.item():.3f}")
        return self.temperature.item()


def expected_calibration_error(confidences, correctness, n_bins=10):
    """
    ECE: how far confidence is from actual accuracy, averaged across
    confidence bins. Lower is better -- 0 means perfectly calibrated.
    Compute before and after fitting temperature to show the fix.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = correctness[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / len(confidences)) * abs(bin_acc - bin_conf)
    return ece


if __name__ == "__main__":
    print("Wrap a trained model in TemperatureScaler, call .fit(X_val, y_val)")
    print("using a validation split SEPARATE from your test set, then compare")
    print("expected_calibration_error() before vs after fitting.")
