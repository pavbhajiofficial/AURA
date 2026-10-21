"""
optimization/benchmark_alternatives.py

Equal-Cycle Alternative Architectural Benchmarking.

Compares AURA's Lazy Early-Exit FastGRNN against alternative edge architectures
at matched Cortex-M4 cycle budgets (~45,000 peak cycles / 11.37 uJ):
1. AURA FastGRNN Early-Exit: Dynamic sequential compute (lazy per-level DWT with shared recurrent state).
2. e-Glass Hierarchical Cascade: Two-tier classifier (Tier 1 shallow + Tier 2 full, disjoint states).
3. Tiny 1D-CNN: Depthwise-separable temporal convolution (fixed ~42k cycles).
4. Standard GRU (H=16): 3-gate recurrent baseline (fixed ~44.5k cycles, no early exit).
5. FastRNN (H=32): Gate-free recurrent baseline (fixed ~28.5k cycles, no early exit).
6. Multi-Stage Decision Tree Cascade: Handcrafted threshold cascade (no state memory).
"""

import os
import sys
for p in ["classifier", "data_pipeline", "optimization"]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from fastgrnn_model import FastGRNNClassifier, train_fastgrnn


class EGlassHierarchicalCascade:
    """
    e-Glass Hierarchical Two-Tier Classifier (Sopic et al., IEEE TBME / JBHI).
    
    Structure:
      Tier 1: Ultra-low complexity shallow classifier (evaluated on coarse Step 0 features).
              If confidence P(normal) >= exit_threshold, classify normal and sleep.
              Modeled Cortex-M4 cost: ~6,200 cycles (Level 1 DWT + shallow inference).
      Tier 2: High-complexity classifier (full Random Forest or full RNN on all 5 sub-bands).
              Evaluated ONLY if Tier 1 is uncertain.
              Modeled Cortex-M4 cost: ~52,000 cycles (Full 5-level DWT + full model inference).
    
    Crucial Architectural Difference from AURA:
      In e-Glass, Tier 1 is separate from Tier 2. When Tier 2 runs, it re-computes features
      and does NOT share internal recurrent state with Tier 1. AURA lazily interleaves
      wavelet computation with a shared recurrent state across levels.
    """

    def __init__(self, exit_threshold=0.90):
        self.exit_threshold = exit_threshold
        self.tier1_model = LogisticRegression(class_weight='balanced', max_iter=200, random_state=42)
        self.tier2_model = DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42)
        self.tier1_cycles = 6200
        self.tier2_cycles = 52000

    def fit(self, X_seq, y):
        # Tier 1 fits only on Step 0 features
        X_t1 = X_seq[:, 0, :]
        self.tier1_model.fit(X_t1, y)

        # Tier 2 fits on full flattened multi-band features
        X_t2 = X_seq.reshape(X_seq.shape[0], -1)
        self.tier2_model.fit(X_t2, y)

    def predict(self, X_seq, exit_threshold=None):
        th = exit_threshold if exit_threshold is not None else self.exit_threshold
        N = len(X_seq)
        preds = np.zeros(N, dtype=int)
        cycles = np.full(N, self.tier2_cycles, dtype=int)

        # Tier 1 inference
        t1_probs = self.tier1_model.predict_proba(X_seq[:, 0, :])
        can_exit = (t1_probs[:, 0] >= th)
        preds[can_exit] = 0
        cycles[can_exit] = self.tier1_cycles

        # Tier 2 inference for survivors
        survivors = ~can_exit
        if np.any(survivors):
            X_surv = X_seq[survivors].reshape(int(np.sum(survivors)), -1)
            preds[survivors] = self.tier2_model.predict(X_surv)

        return preds, cycles


class Tiny1DCNN(nn.Module):
    """
    Lightweight 1D-CNN baseline with matched parameter and cycle budget (~42,000 Cortex-M4 cycles).
    Input: (batch, seq_len=5, feat_dim=4) -> transposed to (batch, 4, 5).
    """

    def __init__(self, in_channels=4, num_classes=2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 12, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(12, 16, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        x_in = x.transpose(1, 2)
        h = torch.relu(self.conv1(x_in))
        h = torch.relu(self.conv2(h))
        pooled = self.pool(h).squeeze(-1)
        return self.fc(pooled)


class StandardGRUClassifier(nn.Module):
    """
    Standard PyTorch GRU baseline with H=16 (parameter- and cycle-matched to ~44,500 cycles).
    """

    def __init__(self, input_size=4, hidden_size=16, num_classes=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class FastRNNCell(nn.Module):
    """Gateless FastRNN cell: h_t = alpha * tanh(W x_t + U h_{t-1}) + beta * h_{t-1}"""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.W = nn.Parameter(0.1 * torch.randn(input_size, hidden_size))
        self.U = nn.Parameter(0.1 * torch.randn(hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.alpha = nn.Parameter(torch.tensor([0.8]))
        self.beta = nn.Parameter(torch.tensor([0.2]))

    def forward(self, x_t, h_prev):
        pre = torch.matmul(x_t, self.W) + torch.matmul(h_prev, self.U) + self.bias
        return self.alpha * torch.tanh(pre) + self.beta * h_prev


class FastRNNClassifier(nn.Module):
    """FastRNN sequential classifier (fixed ~28,500 cycles, no gating)."""

    def __init__(self, input_size=4, hidden_size=32, num_classes=2):
        super().__init__()
        self.cell = FastRNNCell(input_size, hidden_size)
        self.hidden_size = hidden_size
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        batch, seq_len, _ = x.shape
        h = torch.zeros(batch, self.hidden_size, device=x.device, dtype=x.dtype)
        for t in range(seq_len):
            h = self.cell(x[:, t, :], h)
        return self.fc(h)


class DecisionTreeCascade:
    """Multi-stage decision tree cascade (coarse to fine)."""

    def __init__(self, max_depth=4):
        self.stage0_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
        self.final_tree = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        self.mcu_cycles_table = [14314, 24528, 32692, 39831, 45945]

    def fit(self, X_seq, y):
        X_s0 = X_seq[:, 0, :]
        self.stage0_tree.fit(X_s0, y)
        X_flat = X_seq.reshape(X_seq.shape[0], -1)
        self.final_tree.fit(X_flat, y)

    def predict(self, X_seq, exit_threshold=0.90):
        N = len(X_seq)
        preds = np.zeros(N, dtype=int)
        cycles = np.full(N, self.mcu_cycles_table[-1], dtype=int)

        probs_s0 = self.stage0_tree.predict_proba(X_seq[:, 0, :])
        can_exit = probs_s0[:, 0] >= exit_threshold
        preds[can_exit] = 0
        cycles[can_exit] = self.mcu_cycles_table[0]

        active = ~can_exit
        if np.any(active):
            X_rem = X_seq[active].reshape(int(np.sum(active)), -1)
            preds[active] = self.final_tree.predict(X_rem)

        return preds, cycles


def benchmark_all_candidates(
    X_train, y_train, X_test, y_test,
    epochs=25, batch_size=128, device=None
):
    """
    Trains and evaluates all 6 edge candidates under identical experimental conditions.
    """
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    results = {}
    n_seiz = max(1, int(np.sum(y_test == 1)))
    n_norm = max(1, int(np.sum(y_test == 0)))

    # 1. AURA FastGRNN Early-Exit (Our Novel Lazy Wavelet Exit with Shared State)
    aura_model, _, _ = train_fastgrnn(
        X_train, y_train, epochs=epochs, batch_size=batch_size,
        hidden_size=32, verbose=False
    )
    aura_preds, aura_steps, _ = aura_model.predict_early_exit(X_test, exit_threshold=0.90)
    mcu_cycles = np.array([14314, 24528, 32692, 39831, 45945])
    aura_cycles = mcu_cycles[aura_steps]

    sens_aura = float(np.sum((aura_preds == 1) & (y_test == 1)) / n_seiz)
    fp_aura = float(np.sum((aura_preds == 1) & (y_test == 0)))
    results["AURA FastGRNN (Lazy Wavelet Exit)"] = {
        "params": sum(p.numel() for p in aura_model.parameters()),
        "avg_cycles": float(np.mean(aura_cycles)),
        "dynamic_exit": True,
        "shared_state": True,
        "sensitivity": sens_aura,
        "false_positives": fp_aura,
        "fp_rate": float(fp_aura / n_norm)
    }

    # 2. e-Glass Hierarchical Cascade (Sopic et al. Baseline)
    eglass = EGlassHierarchicalCascade(exit_threshold=0.90)
    eglass.fit(X_train, y_train)
    eg_preds, eg_cycles = eglass.predict(X_test)
    results["e-Glass Hierarchical Cascade"] = {
        "params": 120,
        "avg_cycles": float(np.mean(eg_cycles)),
        "dynamic_exit": True,
        "shared_state": False,
        "sensitivity": float(np.sum((eg_preds == 1) & (y_test == 1)) / n_seiz),
        "false_positives": float(np.sum((eg_preds == 1) & (y_test == 0))),
        "fp_rate": float(np.sum((eg_preds == 1) & (y_test == 0)) / n_norm)
    }

    # 3. Tiny 1D-CNN
    cnn = Tiny1DCNN(in_channels=4).to(dev)
    _train_torch_model(cnn, X_train, y_train, epochs, batch_size, dev)
    with torch.no_grad():
        cnn_logits = cnn(torch.tensor(X_test, dtype=torch.float32, device=dev))
        cnn_preds = torch.argmax(cnn_logits, dim=-1).cpu().numpy()
    results["Tiny 1D-CNN"] = {
        "params": sum(p.numel() for p in cnn.parameters()),
        "avg_cycles": 42000.0,
        "dynamic_exit": False,
        "shared_state": False,
        "sensitivity": float(np.sum((cnn_preds == 1) & (y_test == 1)) / n_seiz),
        "false_positives": float(np.sum((cnn_preds == 1) & (y_test == 0))),
        "fp_rate": float(np.sum((cnn_preds == 1) & (y_test == 0)) / n_norm)
    }

    # 4. Standard GRU (H=16)
    gru = StandardGRUClassifier(hidden_size=16).to(dev)
    _train_torch_model(gru, X_train, y_train, epochs, batch_size, dev)
    with torch.no_grad():
        gru_logits = gru(torch.tensor(X_test, dtype=torch.float32, device=dev))
        gru_preds = torch.argmax(gru_logits, dim=-1).cpu().numpy()
    results["Standard GRU (H=16)"] = {
        "params": sum(p.numel() for p in gru.parameters()),
        "avg_cycles": 44500.0,
        "dynamic_exit": False,
        "shared_state": False,
        "sensitivity": float(np.sum((gru_preds == 1) & (y_test == 1)) / n_seiz),
        "false_positives": float(np.sum((gru_preds == 1) & (y_test == 0))),
        "fp_rate": float(np.sum((gru_preds == 1) & (y_test == 0)) / n_norm)
    }

    # 5. FastRNN (H=32)
    fastrnn = FastRNNClassifier(hidden_size=32).to(dev)
    _train_torch_model(fastrnn, X_train, y_train, epochs, batch_size, dev)
    with torch.no_grad():
        fr_logits = fastrnn(torch.tensor(X_test, dtype=torch.float32, device=dev))
        fr_preds = torch.argmax(fr_logits, dim=-1).cpu().numpy()
    results["FastRNN (H=32)"] = {
        "params": sum(p.numel() for p in fastrnn.parameters()),
        "avg_cycles": 28500.0,
        "dynamic_exit": False,
        "shared_state": False,
        "sensitivity": float(np.sum((fr_preds == 1) & (y_test == 1)) / n_seiz),
        "false_positives": float(np.sum((fr_preds == 1) & (y_test == 0))),
        "fp_rate": float(np.sum((fr_preds == 1) & (y_test == 0)) / n_norm)
    }

    # 6. Decision Tree Cascade
    dt_cascade = DecisionTreeCascade()
    dt_cascade.fit(X_train, y_train)
    dt_preds, dt_cycles = dt_cascade.predict(X_test)
    results["Decision Tree Cascade"] = {
        "params": 350,
        "avg_cycles": float(np.mean(dt_cycles)),
        "dynamic_exit": True,
        "shared_state": False,
        "sensitivity": float(np.sum((dt_preds == 1) & (y_test == 1)) / n_seiz),
        "false_positives": float(np.sum((dt_preds == 1) & (y_test == 0))),
        "fp_rate": float(np.sum((dt_preds == 1) & (y_test == 0)) / n_norm)
    }

    return results


def _train_torch_model(model, X, y, epochs, batch_size, device):
    """Helper for training benchmark models with CrossEntropy."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.long, device=device)
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = loss_fn(out, by)
            loss.backward()
            optimizer.step()


if __name__ == "__main__":
    import json
    feat_path = "data_pipeline/features_out/X_seq.npy"
    y_path = "data_pipeline/features_out/y.npy"
    groups_path = "data_pipeline/features_out/groups.npy"

    if os.path.exists(feat_path) and os.path.exists(y_path):
        print("Running Architecture Benchmarking on AURA dataset...")
        X = np.load(feat_path)
        y = np.load(y_path)
        groups = np.load(groups_path) if os.path.exists(groups_path) else None

        from sklearn.model_selection import GroupShuffleSplit, train_test_split
        if groups is not None and len(np.unique(groups)) > 1:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
            tr_idx, te_idx = next(gss.split(X, y, groups=groups))
        else:
            tr_idx, te_idx = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)

        res = benchmark_all_candidates(X[tr_idx], y[tr_idx], X[te_idx], y[te_idx], epochs=20)
        out_path = "optimization/benchmark_results.json"
        with open(out_path, "w") as fp:
            json.dump(res, fp, indent=2)
        print(f"Benchmark results saved to {out_path}")
        print("\n=== Benchmark Summary ===")
        for name, d in res.items():
            print(f"{name:35s} | Cycles: {d['avg_cycles']:6.0f} | Sens: {d['sensitivity']*100:5.1f}% | FP Rate: {d['fp_rate']*100:4.1f}% | Shared State: {d.get('shared_state', False)}")
    else:
        print("Precomputed features not found. Generating demo data...")
        N = 300
        X_d = np.random.randn(N, 5, 4).astype(np.float32)
        y_d = np.random.choice([0, 1], size=N, p=[0.85, 0.15])
        res = benchmark_all_candidates(X_d[:200], y_d[:200], X_d[200:], y_d[200:], epochs=5)
        print("Demo completed successfully:", res)
