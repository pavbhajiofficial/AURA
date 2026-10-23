"""
classifier/fastgrnn_model.py

Swaps the plain LSTM for Microsoft EdgeML's FastGRNN -- same training
loop shape as rnn_model.py, far smaller and cheaper model, designed
specifically for microcontroller deployment. Requires EdgeML installed
locally (see setup notes -- it's a git clone + local pip install, not
a normal PyPI package).
"""

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split, GroupShuffleSplit

try:
    from edgeml_pytorch.graph.rnn import FastGRNNCell
except ImportError:
    class FastGRNNCell(nn.Module):
        """
        Native PyTorch implementation of FastGRNN Cell (Kusupati et al., NeurIPS 2018).
        Supports full-rank and low-rank factorized recurrent matrices (uRank, wRank).
        Computes:
          pre = x_t @ W + h_{t-1} @ U
          z = sigmoid(pre + bias_gate)
          c = tanh(pre + bias_update)
          h_t = z * h_{t-1} + (zeta * (1 - z) + nu) * c
        """
        def __init__(self, input_size, hidden_size, wRank=None, uRank=None, zeta=1.0, nu=1.0):
            super().__init__()
            self.input_size = input_size
            self.hidden_size = hidden_size
            self.wRank = wRank
            self.uRank = uRank

            # W matrix (input to hidden)
            if wRank is not None and wRank < min(input_size, hidden_size):
                self.W1 = nn.Parameter(torch.randn(input_size, wRank) * 0.1)
                self.W2 = nn.Parameter(torch.randn(wRank, hidden_size) * 0.1)
            else:
                self.W = nn.Parameter(torch.randn(input_size, hidden_size) * 0.1)

            # U matrix (hidden to hidden)
            if uRank is not None and uRank < hidden_size:
                self.U1 = nn.Parameter(torch.randn(hidden_size, uRank) * 0.1)
                self.U2 = nn.Parameter(torch.randn(uRank, hidden_size) * 0.1)
            else:
                self.U = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.1)

            self.bias_gate = nn.Parameter(torch.zeros(hidden_size))
            self.bias_update = nn.Parameter(torch.zeros(hidden_size))
            self.zeta = nn.Parameter(torch.tensor(zeta, dtype=torch.float32))
            self.nu = nn.Parameter(torch.tensor(nu, dtype=torch.float32))

        def forward(self, x, h):
            if hasattr(self, 'W'):
                w_comp = torch.matmul(x, self.W)
            else:
                w_comp = torch.matmul(torch.matmul(x, self.W1), self.W2)

            if hasattr(self, 'U'):
                u_comp = torch.matmul(h, self.U)
            else:
                u_comp = torch.matmul(torch.matmul(h, self.U1), self.U2)

            pre = w_comp + u_comp
            z = torch.sigmoid(pre + self.bias_gate)
            c = torch.tanh(pre + self.bias_update)
            h_next = z * h + (self.zeta * (1.0 - z) + self.nu) * c
            return h_next
try:
    from training_utils import balanced_class_weights, get_device
except ImportError:
    from classifier.training_utils import balanced_class_weights, get_device

try:
    from features import (
        PROGRESSIVE_STEP_TOTAL_CYCLES, PROGRESSIVE_STEP_ENERGY_UJ,
        PROGRESSIVE_FULL_CYCLES, PROGRESSIVE_FULL_ENERGY_UJ
    )
except ImportError:
    from data_pipeline.features import (
        PROGRESSIVE_STEP_TOTAL_CYCLES, PROGRESSIVE_STEP_ENERGY_UJ,
        PROGRESSIVE_FULL_CYCLES, PROGRESSIVE_FULL_ENERGY_UJ
    )



class FastGRNNClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_classes=2, num_steps=5):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.num_steps = num_steps
        self.cell = FastGRNNCell(input_size, hidden_size)
        # Mechanism 2: Multi-head output architecture -- one linear head per wavelet sub-band step
        self.heads = nn.ModuleList([nn.Linear(hidden_size, num_classes) for _ in range(num_steps)])
        # Backward-compatibility alias to the final head
        self.fc = self.heads[-1]

    def forward(self, x, all_steps=False):
        batch, seq_len, _ = x.shape
        h = torch.zeros(batch, self.hidden_size, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(seq_len):
            h = self.cell(x[:, t, :], h)  # causal -- only ever sees up to timestep t
            head_idx = min(t, len(self.heads) - 1)
            outs.append(self.heads[head_idx](h))
        return outs if all_steps else outs[-1]

    def step(self, xt, h, step_idx):
        """Single streaming step for real-time edge execution."""
        h_next = self.cell(xt, h)
        head_idx = min(step_idx, len(self.heads) - 1)
        logits = self.heads[head_idx](h_next)
        return h_next, logits

    def predict_early_exit(
        self, x, exit_threshold=0.90, exit_thresholds=None,
        seizure_threshold=0.50, logit_adj=None, temperatures=None,
        min_exit_step=2
    ):
        """
        Mechanism 2: Streaming early exit inference with optional per-level thresholds,
        logit adjustments (prior-shift correction), and per-head temperature scaling.
        Evaluates sub-bands finest-first and exits early when the model is
        confidently normal (P(normal) >= threshold_t). Early exit only
        classifies as normal, never declaring seizure early.

        Wavelet compute relative costs:
          - Step 0 (Level 1 DWT): 52% of compute (saves 48%)
          - Step 1 (Level 2 DWT): 78% of compute (saves 22%)
          - Step 2 (Level 3 DWT): 91% of compute (saves 9%)
          - Step 3 (Level 4 detail): 97% of compute (saves 3%)
          - Step 4 (Level 4 approx): 100% of compute (saves 0%)

        min_exit_step: Earliest DWT step allowed to exit early (default 2 = Level 3, 16-32 Hz).
        Restricting early exit to steps >= 2 prevents premature step-0/1 collapse where the
        classifier discards rhythmic seizure activity before seeing the ictal 0.5-16 Hz bands.
        """
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        device = next(self.parameters()).device
        x = x.to(device)

        single = (x.dim() == 2 or (x.dim() == 3 and x.shape[0] == 1))
        if x.dim() == 2:
            x = x.unsqueeze(0)
        batch, seq_len, _ = x.shape

        mcu_cycles_table = PROGRESSIVE_STEP_TOTAL_CYCLES
        mcu_energy_table = PROGRESSIVE_STEP_ENERGY_UJ
        level_costs = [c / PROGRESSIVE_FULL_CYCLES for c in mcu_cycles_table]

        h = torch.zeros(batch, self.hidden_size, device=device, dtype=x.dtype)
        preds = np.zeros(batch, dtype=int)
        exit_steps = np.full(batch, seq_len - 1, dtype=int)
        costs = np.full(batch, 1.0, dtype=float)
        cycles = np.full(batch, mcu_cycles_table[-1], dtype=int)
        energy_uj = np.full(batch, mcu_energy_table[-1], dtype=float)
        active = np.ones(batch, dtype=bool)

        # Convert logit adjustment to tensor if provided
        adj_tensor = None
        if logit_adj is not None:
            adj_tensor = torch.tensor(logit_adj, dtype=torch.float32, device=device)

        for t in range(seq_len):
            h, logits = self.step(x[:, t, :], h, t)

            # 1. Apply logit adjustment for class prior shift
            if adj_tensor is not None:
                logits = logits + adj_tensor

            # 2. Apply per-head temperature scaling
            if temperatures is not None:
                T_t = float(temperatures[t]) if hasattr(temperatures, "__getitem__") else float(temperatures)
                logits = logits / max(1e-4, T_t)

            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

            if t < seq_len - 1 and t >= min_exit_step:
                p_norm = probs[:, 0]
                th_t = exit_thresholds[t] if (exit_thresholds is not None and t < len(exit_thresholds)) else exit_threshold
                can_exit = (p_norm >= th_t) & active
                if np.any(can_exit):
                    preds[can_exit] = 0
                    exit_steps[can_exit] = t
                    costs[can_exit] = level_costs[t]
                    cycles[can_exit] = mcu_cycles_table[t]
                    energy_uj[can_exit] = mcu_energy_table[t]
                    active[can_exit] = False

            if not np.any(active):
                break

        if np.any(active):
            p_seizure = probs[active, 1] if self.num_classes == 2 else 1.0 - probs[active, 0]
            preds[active] = (p_seizure >= seizure_threshold).astype(int)
            exit_steps[active] = seq_len - 1
            costs[active] = level_costs[-1]
            cycles[active] = mcu_cycles_table[-1]
            energy_uj[active] = mcu_energy_table[-1]

        if single:
            return preds[0], exit_steps[0], costs[0]
        return preds, exit_steps, costs

    def predict_progressive_raw(
        self,
        raw_window,
        normalizer=None,
        exit_threshold=0.90,
        exit_thresholds=None,
        seizure_threshold=0.50,
        logit_adj=None,
        temperatures=None,
        min_exit_step=2,
        bilateral=False,
        bilateral_mode="joint"
    ):
        """
        Truly Progressive On-Demand EEG Inference directly from Raw Samples (Mechanism 2):
        Progressively executes DWT levels on-demand (Level 1 first).
        At each step t:
          1. Computes DWT level t and extracts biophysical features.
          2. Applies online normalizer (if provided).
          3. Advances FastGRNN recurrent state for step t.
          4. Evaluates linear head t.
          5. If P(normal) >= exit_threshold_t (and t >= min_exit_step):
             EXITS EARLY! Subsequent DWT levels (t+1..4) are COMPLETELY DEFERRED,
             physically saving CPU cycles, RAM, and battery energy.

        Returns:
          pred (0=normal, 1=seizure), exit_step (0..4), cycles_spent, energy_uj, prob_seiz
        """
        try:
            from features import (
                ProgressiveWaveletExtractor,
                ProgressiveBilateralWaveletExtractor,
                PROGRESSIVE_STEP_TOTAL_CYCLES,
                PROGRESSIVE_STEP_ENERGY_UJ,
                _EPS
            )
        except ImportError:
            from data_pipeline.features import (
                ProgressiveWaveletExtractor,
                ProgressiveBilateralWaveletExtractor,
                PROGRESSIVE_STEP_TOTAL_CYCLES,
                PROGRESSIVE_STEP_ENERGY_UJ,
                _EPS
            )

        device = next(self.parameters()).device
        if bilateral:
            extractor = ProgressiveBilateralWaveletExtractor(raw_window, mode=bilateral_mode)
        else:
            extractor = ProgressiveWaveletExtractor(raw_window)

        h = torch.zeros(1, self.hidden_size, device=device)
        adj_tensor = torch.tensor(logit_adj, dtype=torch.float32, device=device) if logit_adj is not None else None

        pred = 0
        exit_step = 4
        p_seiz = 0.0

        for t in range(5):
            # 1. Truly on-demand DWT filter bank and feature computation
            step_feats = extractor.compute_step(t)
            raw_t = np.array(step_feats, dtype=np.float32)

            # 2. Online normalization if available
            if normalizer is not None:
                xt_np = normalizer(raw_t[np.newaxis, :]) if hasattr(normalizer, "__call__") else raw_t
            else:
                log_f = np.log10(np.clip(raw_t, _EPS, None))
                xt_np = np.clip(log_f, -10.0, 10.0)

            xt_t = torch.tensor(xt_np, dtype=torch.float32, device=device)
            if xt_t.dim() == 1:
                xt_t = xt_t.unsqueeze(0)

            # 3. FastGRNN single streaming step
            h, logits = self.step(xt_t, h, t)

            if adj_tensor is not None:
                logits = logits + adj_tensor
            if temperatures is not None:
                T_t = float(temperatures[t]) if hasattr(temperatures, "__getitem__") else float(temperatures)
                logits = logits / max(1e-4, T_t)

            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]
            p_norm = float(probs[0])
            p_seiz = float(probs[1]) if self.num_classes == 2 else float(1.0 - probs[0])

            # 4. Check early exit
            if t < 4 and t >= min_exit_step:
                th_t = exit_thresholds[t] if (exit_thresholds is not None and t < len(exit_thresholds)) else exit_threshold
                if p_norm >= th_t:
                    pred = 0
                    exit_step = t
                    break  # EARLY EXIT: Subsequent DWT levels (t+1..4) are never computed!
            elif t == 4:
                pred = int(p_seiz >= seizure_threshold)
                exit_step = 4

        cycles_spent = PROGRESSIVE_STEP_TOTAL_CYCLES[exit_step]
        energy_uj = PROGRESSIVE_STEP_ENERGY_UJ[exit_step]

        return pred, exit_step, cycles_spent, energy_uj, p_seiz

    def load_state_dict(self, state_dict, strict=True):
        # Gracefully handle legacy single-head checkpoints
        if "fc.weight" in state_dict and "heads.0.weight" not in state_dict:
            fc_w = state_dict["fc.weight"]
            fc_b = state_dict["fc.bias"]
            for i in range(len(self.heads)):
                state_dict[f"heads.{i}.weight"] = fc_w.clone()
                state_dict[f"heads.{i}.bias"] = fc_b.clone()
        return super().load_state_dict(state_dict, strict=False)


def train_fastgrnn(
    X, y, X_val=None, y_val=None, groups=None, hidden_size=32,
    batch_size=256, epochs=50, lr=0.01, weight_decay=1e-4, patience=10,
    seed=42, device=None, step_weights=None, num_classes=2,
    augment_gain=True, gain_range=(0.7, 1.5), std_norm=None,
    selective_early_loss=True, fn_penalty=4.0,
    cycle_cost_weight=0.0,
    verbose=True
):
    """
    Trains FastGRNN using mini-batch gradient descent with learning rate scheduling,
    selective classification on early exit heads, cycle cost penalty, and early stopping.

    Parameters:
      X: Training input features (N, num_steps, num_features).
      y: Training labels (N,).
      X_val, y_val: Optional explicit validation set. If None and groups provided,
                    performs a grouped split; otherwise trains on full X.
      batch_size: Mini-batch size (default 256).
      epochs: Real training epochs (default 50).
      lr: Initial learning rate (default 0.01).
      weight_decay: L2 regularization factor.
      patience: Epochs without validation loss improvement before early stopping.
      seed: Random seed for reproducibility across numpy, torch and cuda.
      augment_gain: If True, applies mathematically exact z-space augmentation with EMG mixing.
      std_norm: Optional feature standard deviations for exact z-space physics scaling.
      selective_early_loss: If True, early heads are trained as selective classifiers with
                            asymmetric penalty on false normals (reject option).
      fn_penalty: Asymmetric loss multiplier for false normals on early heads (default 4.0).
      cycle_cost_weight: Weight for differentiable expected cycle cost penalty (default 0.05).
    """
    import sys
    sys.path.append("data_pipeline")
    try:
        from features import apply_zspace_augmentation
    except ImportError:
        from data_pipeline.features import apply_zspace_augmentation

    device = get_device(device)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Determine train and validation sets
    if X_val is not None and y_val is not None:
        X_train, y_train = X, y
        X_eval, y_eval = X_val, y_val
    elif groups is not None and len(np.unique(groups)) > 1:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train_idx, val_idx = next(gss.split(X, y, groups=groups))
        X_train, X_eval = X[train_idx], X[val_idx]
        y_train, y_eval = y[train_idx], y[val_idx]
        if verbose:
            print(f"Grouped train/val split across {len(np.unique(groups))} recordings:")
            print(f"  Train: {len(y_train)} windows ({int(y_train.sum())} seizures)")
            print(f"  Val  : {len(y_eval)} windows ({int(y_eval.sum())} seizures)")
    else:
        # Train on full provided training data
        X_train, y_train = X, y
        X_eval, y_eval = None, None

    if step_weights is None:
        step_weights = [0.1, 0.1, 0.2, 0.3, 1.0]

    std_norm_use = std_norm
    if std_norm_use is None:
        if os.path.exists("data_pipeline/features_out/norm_stats.npz"):
            try:
                stats = np.load("data_pipeline/features_out/norm_stats.npz")
                std_norm_use = stats["std"]
            except Exception:
                pass
        if std_norm_use is None:
            std_norm_use = np.std(X_train, axis=0)
            std_norm_use[std_norm_use < 1e-4] = 1.0

    model = FastGRNNClassifier(
        input_size=X_train.shape[2], hidden_size=hidden_size,
        num_classes=num_classes, num_steps=X_train.shape[1]
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)
    loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(y_train, num_classes=num_classes, device=device))

    # Mini-batch DataLoader
    from torch.utils.data import TensorDataset, DataLoader
    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = epochs
    no_improve_epochs = 0

    if X_eval is not None and y_eval is not None:
        eval_X_t = torch.tensor(X_eval, dtype=torch.float32, device=device)
        eval_y_t = torch.tensor(y_eval, dtype=torch.long, device=device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            if augment_gain and batch_X.shape[2] >= 4:
                # Physics-grounded z-space gain and drift augmentation
                batch_np = batch_X.cpu().numpy()
                y_np = batch_y.cpu().numpy()
                batch_aug = apply_zspace_augmentation(
                    batch_np, std_norm=std_norm_use, y=y_np,
                    gain_range=gain_range, drift_std=0.04, emg_prob=0.0, drop_prob=0.02
                )
                batch_X = torch.tensor(batch_aug, dtype=torch.float32, device=device)

            optimizer.zero_grad()
            outs = model(batch_X, all_steps=True)

            # 1. Base task loss across heads with selective classification on early heads
            step_losses = []
            for t, (w, out_t) in enumerate(zip(step_weights, outs)):
                if selective_early_loss and t < len(outs) - 1:
                    probs_t = torch.softmax(out_t, dim=-1)
                    p0 = probs_t[:, 0].clamp(min=1e-7, max=1.0 - 1e-7)
                    p1 = probs_t[:, 1].clamp(min=1e-7, max=1.0 - 1e-7)
                    loss_norm = -(1.0 - batch_y.float()) * torch.log(p0)
                    loss_seiz = -fn_penalty * batch_y.float() * torch.log(p1)
                    l_t = (loss_norm + loss_seiz).mean()
                else:
                    l_t = loss_fn(out_t, batch_y)
                step_losses.append(w * l_t)
            task_loss = sum(step_losses)

            # 2. Differentiable expected cycle cost penalty
            if cycle_cost_weight > 0.0 and len(outs) == 5:
                cycle_costs = torch.tensor(PROGRESSIVE_STEP_TOTAL_CYCLES, dtype=torch.float32, device=device) / float(PROGRESSIVE_FULL_CYCLES)
                q = [torch.softmax(out_t, dim=-1)[:, 0] for out_t in outs]
                pi0 = q[0]
                pi1 = (1.0 - q[0]) * q[1]
                pi2 = (1.0 - q[0]) * (1.0 - q[1]) * q[2]
                pi3 = (1.0 - q[0]) * (1.0 - q[1]) * (1.0 - q[2]) * q[3]
                pi4 = (1.0 - q[0]) * (1.0 - q[1]) * (1.0 - q[2]) * (1.0 - q[3])
                exp_cycles = (pi0 * cycle_costs[0] + pi1 * cycle_costs[1] +
                              pi2 * cycle_costs[2] + pi3 * cycle_costs[3] +
                              pi4 * cycle_costs[4])
                cost_penalty = ((1.0 - batch_y.float()) * exp_cycles).mean()
                total_step_loss = task_loss + cycle_cost_weight * cost_penalty
            else:
                total_step_loss = task_loss

            total_step_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += total_step_loss.item() * len(batch_y)

        train_loss = total_loss / len(X_train)

        # Validation evaluation
        if X_eval is not None and y_eval is not None:
            model.eval()
            with torch.no_grad():
                val_outs = model(eval_X_t, all_steps=True)
                val_loss = sum(w * loss_fn(out, eval_y_t) for w, out in zip(step_weights, val_outs)).item()

            scheduler.step(val_loss)

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch:2d}: train_loss = {train_loss:.4f} | val_loss = {val_loss:.4f} (best: {best_val_loss:.4f})")

            if no_improve_epochs >= patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch} (no val_loss improvement for {patience} epochs).")
                break
        else:
            scheduler.step(train_loss)
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch:2d}: train_loss = {train_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    model.best_epoch = best_epoch
    model.best_val_loss = best_val_loss
    return model, X_eval, y_eval


if __name__ == "__main__":
    device = get_device()
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    X = np.load("data_pipeline/features_out/X_seq.npy")
    y = np.load("data_pipeline/features_out/y.npy")
    groups = np.load("data_pipeline/features_out/groups.npy") if os.path.exists("data_pipeline/features_out/groups.npy") else None

    model, X_test, y_test = train_fastgrnn(X, y, groups=groups, device=device)

    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()
    accuracy = (preds == y_test).mean()
    total_seizures = int(y_test.sum())
    seizures_caught = int(((preds == 1) & (y_test == 1)).sum())
    sens = seizures_caught / max(1, total_seizures)
    false_positives = int(((preds == 1) & (y_test == 0)).sum())
    total_hours = (len(y_test) * 1.0) / 3600.0 if len(y_test) > 0 else 1.0
    fa_per_hour = false_positives / max(0.01, total_hours)

    print(f"\nFastGRNN full-pass test accuracy: {accuracy:.3f}")
    print(f"Seizures caught: {seizures_caught} / {total_seizures} ({sens*100:.1f}%)")
    print(f"False alarms: {false_positives} windows ({fa_per_hour:.2f} per hour over {total_hours:.2f} h)")

    # Evaluate Early-Exit streaming inference
    ee_preds, ee_steps, ee_costs = model.predict_early_exit(X_test, exit_threshold=0.90)
    ee_acc = (ee_preds == y_test).mean()
    ee_sens = ((ee_preds == 1) & (y_test == 1)).sum() / max(1, total_seizures)
    mean_savings = (1.0 - ee_costs.mean()) * 100.0
    print(f"Early-exit test accuracy: {ee_acc:.3f} | Sensitivity: {ee_sens:.3f}")
    print(f"Average compute savings across test set: {mean_savings:.1f}%")
    print(f"Exit step distribution (0=Band 1 earliest exit, 4=full pass): {np.bincount(ee_steps, minlength=5).tolist()}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model size: {n_params} parameters (5 multi-step heads included)")

    os.makedirs("classifier/saved_models", exist_ok=True)
    torch.save(model.state_dict(), "classifier/saved_models/fastgrnn_model.pt")
    print("Saved model to classifier/saved_models/fastgrnn_model.pt")

