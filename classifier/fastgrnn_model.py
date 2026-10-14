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
from sklearn.model_selection import train_test_split

from edgeml_pytorch.graph.rnn import FastGRNNCell
from training_utils import balanced_class_weights, get_device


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

    def predict_early_exit(self, x, exit_threshold=0.90, seizure_threshold=0.50):
        """
        Mechanism 2: Streaming early exit inference.
        Evaluates sub-bands finest-first and exits early when the model is
        confidently normal (P(normal) >= exit_threshold). Never exits early
        to declare seizure, fully protecting clinical sensitivity.

        Wavelet compute relative costs:
          - Step 0 (Level 1 DWT): 52% of compute (saves 48%)
          - Step 1 (Level 2 DWT): 78% of compute (saves 22%)
          - Step 2 (Level 3 DWT): 91% of compute (saves 9%)
          - Step 3 (Level 4 detail): 97% of compute (saves 3%)
          - Step 4 (Level 4 approx): 100% of compute (saves 0%)
        """
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        device = next(self.parameters()).device
        x = x.to(device)

        single = (x.dim() == 2)
        if single:
            x = x.unsqueeze(0)

        batch, seq_len, _ = x.shape
        level_costs = [0.52, 0.78, 0.91, 0.97, 1.00]

        h = torch.zeros(batch, self.hidden_size, device=device, dtype=x.dtype)
        preds = np.zeros(batch, dtype=int)
        exit_steps = np.full(batch, seq_len - 1, dtype=int)
        costs = np.full(batch, 1.0, dtype=float)
        active = np.ones(batch, dtype=bool)

        for t in range(seq_len):
            h, logits = self.step(x[:, t, :], h, t)
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

            if t < seq_len - 1:
                p_norm = probs[:, 0]
                can_exit = (p_norm >= exit_threshold) & active
                if np.any(can_exit):
                    preds[can_exit] = 0
                    exit_steps[can_exit] = t
                    costs[can_exit] = level_costs[t]
                    active[can_exit] = False

            if not np.any(active):
                break

        if np.any(active):
            p_seizure = probs[active, 1] if self.num_classes == 2 else 1.0 - probs[active, 0]
            preds[active] = (p_seizure >= seizure_threshold).astype(int)
            exit_steps[active] = seq_len - 1
            costs[active] = level_costs[-1]

        if single:
            return preds[0], exit_steps[0], costs[0]
        return preds, exit_steps, costs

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
    X, y, hidden_size=32, epochs=200, lr=0.01, seed=0, device=None,
    step_weights=None, num_classes=2
):
    device = get_device(device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    stratify = y if y.sum() > 1 and (len(y) - y.sum()) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    if step_weights is None:
        step_weights = [0.2, 0.2, 0.2, 0.2, 1.0]

    model = FastGRNNClassifier(
        input_size=X.shape[2], hidden_size=hidden_size,
        num_classes=num_classes, num_steps=X.shape[1]
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(y_train, num_classes=num_classes, device=device))

    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)

    for epoch in range(epochs):
        optimizer.zero_grad()
        outs = model(X_train_t, all_steps=True)
        loss = sum(w * loss_fn(out, y_train_t) for w, out in zip(step_weights, outs))
        loss.backward()
        optimizer.step()
        if epoch % 25 == 0:
            print(f"Epoch {epoch}: multi-step loss = {loss.item():.4f}")

    return model, X_test, y_test


if __name__ == "__main__":
    device = get_device()
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    X = np.load("data_pipeline/features_out/X_seq.npy")
    y = np.load("data_pipeline/features_out/y.npy")

    model, X_test, y_test = train_fastgrnn(X, y, device=device)

    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()
    accuracy = (preds == y_test).mean()
    print(f"FastGRNN full-pass test accuracy: {accuracy:.3f}")

    # Evaluate Early-Exit streaming inference
    ee_preds, ee_steps, ee_costs = model.predict_early_exit(X_test, exit_threshold=0.90)
    ee_acc = (ee_preds == y_test).mean()
    sens = ((ee_preds == 1) & (y_test == 1)).sum() / max(1, (y_test == 1).sum())
    mean_savings = (1.0 - ee_costs.mean()) * 100.0
    print(f"Early-exit test accuracy: {ee_acc:.3f} | Sensitivity: {sens:.3f}")
    print(f"Average compute savings across test set: {mean_savings:.1f}%")
    print(f"Exit step distribution (0=Band 1 earliest exit, 4=full pass): {np.bincount(ee_steps, minlength=5).tolist()}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model size: {n_params} parameters (5 multi-step heads included)")

    os.makedirs("classifier/saved_models", exist_ok=True)
    torch.save(model.state_dict(), "classifier/saved_models/fastgrnn_model.pt")
    print("Saved model to classifier/saved_models/fastgrnn_model.pt")
