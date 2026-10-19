"""
optimization/calibration.py

Probability calibration and class-prior alignment for multi-stage early-exit FastGRNN.

Features:
1. apply_logit_adjustment: Corrects prior shift induced by class-weighted loss (e.g., balanced weights).
2. PerHeadCalibrator: Fits individual temperatures [T_0, ..., T_4] for each wavelet exit head
   on a held-out validation set.
3. expected_calibration_error (ECE): Reliability diagram metric before and after calibration.
4. Legacy TemperatureScaler: Single-head scaler maintained for backward compatibility.
"""

import numpy as np
import torch
import torch.nn as nn


def apply_logit_adjustment(logits, class_weights=None, prior_ratio=None, tau=1.0):
    """
    Applies logit adjustment to correct for class-imbalance prior shifts.
    
    When training with class weights w = [w_0, w_1], the effective training prior is
    shifted to \\tilde{\\pi}_k \\propto w_k \\pi_k. Logit adjustment restores true posterior
    probabilities at inference time:
        logits_adj = logits - tau * log(class_weights)
    or
        logits_adj = logits + tau * log(target_prior / train_prior)

    Args:
        logits: Tensor or ndarray of shape (batch, num_classes) or (batch,)
        class_weights: List, ndarray, or Tensor of positive weights [w_0, w_1, ...]
        prior_ratio: List, ndarray, or Tensor of ratio [pi_target / pi_train]
        tau: Temperature parameter for adjustment (default 1.0)

    Returns:
        Adjusted logits of same type and shape as input.
    """
    is_torch = isinstance(logits, torch.Tensor)
    if is_torch:
        device = logits.device
        dtype = logits.dtype

    if class_weights is not None:
        if is_torch:
            cw = torch.as_tensor(class_weights, dtype=dtype, device=device)
            delta = -tau * torch.log(cw + 1e-8)
        else:
            cw = np.asarray(class_weights, dtype=np.float32)
            delta = -tau * np.log(cw + 1e-8)
    elif prior_ratio is not None:
        if is_torch:
            pr = torch.as_tensor(prior_ratio, dtype=dtype, device=device)
            delta = tau * torch.log(pr + 1e-8)
        else:
            pr = np.asarray(prior_ratio, dtype=np.float32)
            delta = tau * np.log(pr + 1e-8)
    else:
        return logits

    if is_torch:
        if logits.dim() == 1 and delta.numel() == 2:
            # Binary logit scalar
            return logits + (delta[1] - delta[0])
        return logits + delta
    else:
        if logits.ndim == 1 and delta.size == 2:
            return logits + (delta[1] - delta[0])
        return logits + delta


class PerHeadCalibrator:
    """
    Learns and applies individual temperature parameters [T_0, T_1, ..., T_{S-1}]
    for each exit head of a multi-exit sequential model.
    """

    def __init__(self, num_heads=5, init_temperature=1.0):
        self.num_heads = num_heads
        self.temperatures = [float(init_temperature)] * num_heads
        self.is_fitted = False

    def fit(self, model, X_val, y_val, num_steps=None, device=None):
        """
        Fits per-head temperatures on a validation set using grid search over NLL.

        Args:
            model: FastGRNNClassifier instance
            X_val: Input array or Tensor (N, seq_len, feat_dim)
            y_val: Target array or Tensor (N,)
            num_steps: Optional number of sequence steps (defaults to model or X_val shape)
            device: torch.device
        """
        if device is None:
            device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")

        if not isinstance(X_val, torch.Tensor):
            X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
        else:
            X_val_t = X_val.to(device)

        if not isinstance(y_val, torch.Tensor):
            y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)
        else:
            y_val_t = y_val.to(device)

        seq_len = num_steps if num_steps is not None else X_val_t.shape[1]
        self.num_heads = seq_len
        self.temperatures = [1.0] * seq_len

        model.eval()
        with torch.no_grad():
            batch = X_val_t.shape[0]
            h = torch.zeros(batch, model.hidden_size, device=device, dtype=X_val_t.dtype)
            head_logits = []
            for t in range(seq_len):
                h, logits = model.step(X_val_t[:, t, :], h, t)
                head_logits.append(logits)

        loss_fn = nn.CrossEntropyLoss()
        temps_grid = torch.logspace(-1.0, 1.0, 200, device=device)  # 0.1 to 10.0

        for t in range(seq_len):
            logits_t = head_logits[t]
            losses = []
            for temp in temps_grid:
                scaled = logits_t / temp
                loss = loss_fn(scaled, y_val_t).item()
                losses.append(loss)
            best_idx = int(np.argmin(losses))
            best_temp = float(temps_grid[best_idx].item())
            self.temperatures[t] = best_temp

        self.is_fitted = True
        return self.temperatures

    def get_temperatures(self):
        return list(self.temperatures)

    def evaluate_calibration(self, model, X_val, y_val, n_bins=10, device=None):
        """
        Returns a dict of per-head ECE before and after temperature scaling.
        """
        if device is None:
            device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")

        if not isinstance(X_val, torch.Tensor):
            X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
        else:
            X_val_t = X_val.to(device)

        y_val_arr = y_val.cpu().numpy() if isinstance(y_val, torch.Tensor) else np.asarray(y_val)

        model.eval()
        with torch.no_grad():
            batch = X_val_t.shape[0]
            seq_len = X_val_t.shape[1]
            h = torch.zeros(batch, model.hidden_size, device=device, dtype=X_val_t.dtype)
            results = []
            for t in range(seq_len):
                h, logits = model.step(X_val_t[:, t, :], h, t)
                raw_probs = torch.softmax(logits, dim=-1).cpu().numpy()
                raw_conf = np.max(raw_probs, axis=1)
                raw_pred = np.argmax(raw_probs, axis=1)
                raw_correct = (raw_pred == y_val_arr).astype(float)
                ece_uncal = expected_calibration_error(raw_conf, raw_correct, n_bins=n_bins)

                temp = self.temperatures[t] if t < len(self.temperatures) else 1.0
                cal_logits = logits / max(1e-4, temp)
                cal_probs = torch.softmax(cal_logits, dim=-1).cpu().numpy()
                cal_conf = np.max(cal_probs, axis=1)
                cal_pred = np.argmax(cal_probs, axis=1)
                cal_correct = (cal_pred == y_val_arr).astype(float)
                ece_cal = expected_calibration_error(cal_conf, cal_correct, n_bins=n_bins)

                results.append({
                    "step": t,
                    "temperature": temp,
                    "ece_uncalibrated": float(ece_uncal),
                    "ece_calibrated": float(ece_cal)
                })
            return results


class TemperatureScaler(nn.Module):
    """
    Wraps a trained single-head model; learns one scalar 'temperature' that reshapes
    output confidence without changing which class wins. Maintained for backward compatibility.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x):
        logits = self.model(x)
        return logits / self.temperature.to(logits.device)

    def fit(self, X_val, y_val, lr=0.01, max_iter=50, device=None):
        """Fit temperature on a VALIDATION set, separate from test set."""
        if device is None:
            device = next(self.model.parameters()).device if list(self.model.parameters()) else torch.device("cpu")
        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
        y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)

        with torch.no_grad():
            logits = self.model(X_val_t)

        loss_fn = nn.CrossEntropyLoss()
        temps = torch.logspace(-1, 1, 200, device=device)
        with torch.no_grad():
            losses = [loss_fn(logits / t, y_val_t).item() for t in temps]
        self.temperature.data.fill_(temps[int(np.argmin(losses))].item())
        return self.temperature.item()


def expected_calibration_error(confidences, correctness, n_bins=10):
    """
    ECE: how far confidence is from actual accuracy, averaged across
    confidence bins. Lower is better -- 0 means perfectly calibrated.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = correctness[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)
