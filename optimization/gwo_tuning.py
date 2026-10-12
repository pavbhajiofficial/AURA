"""
optimization/gwo_tuning.py

Deployment-aware GWO tuning.

Instead of optimizing FastGRNN purely for classification accuracy, this
optimizes a weighted combination of:
  - classification error
  - memory footprint      (parameter count -- a real proxy for SRAM/Flash usage)
  - estimated latency     (multiply-accumulate ops per forward pass)

Both proxies are computed directly from the model's architecture, so this
runs entirely on a laptop -- no hardware needed yet. The real numbers you
measure on the XIAO in October then tell you how good these proxies were,
which is itself worth reporting.
"""

import torch
import torch.nn as nn
from mealpy import GWO, FloatVar
from edgeml_pytorch.graph.rnn import FastGRNNCell


def count_params(model):
    """Total trainable parameters -- direct proxy for memory footprint."""
    return sum(p.numel() for p in model.parameters())


def estimate_macs(input_size, hidden_size, seq_len):
    """
    Rough multiply-accumulate count for one FastGRNN forward pass.
    FastGRNN does two main matrix multiplies per timestep
    (input->hidden, hidden->hidden). Not cycle-exact, but consistent
    enough to RANK configurations against each other during the search.
    """
    macs_per_step = (input_size * hidden_size) + (hidden_size * hidden_size)
    return macs_per_step * seq_len


class FastGRNNClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes=2):
        super().__init__()
        self.cell = FastGRNNCell(input_size, hidden_size)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.hidden_size = hidden_size

    def forward(self, x):
        batch, seq_len, _ = x.shape
        h = torch.zeros(batch, self.hidden_size, device=x.device, dtype=x.dtype)
        for t in range(seq_len):
            h = self.cell(x[:, t, :], h)  # causal: only sees up to timestep t
        return self.fc(h)


def train_and_get_error(hidden_size, X_train, y_train, X_val, y_val, epochs=10, device=None):
    """Quick training run. Returns (1 - accuracy) and the trained model."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FastGRNNClassifier(input_size=X_train.shape[2], hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)

    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = loss_fn(out, y_train_t)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
        preds = model(X_val_t).argmax(dim=1).cpu().numpy()
    accuracy = (preds == y_val).mean()
    return 1 - accuracy, model


def deployment_aware_fitness(solution, X_train, y_train, X_val, y_val, seq_len,
                              alpha=0.6, beta=0.2, gamma=0.2, device=None):
    """
    Combined objective:
        alpha * classification_error
      + beta  * normalized_memory
      + gamma * normalized_latency

    alpha/beta/gamma are your dials. Run this a couple of times with
    different weightings and report the tradeoff curve -- that's your
    "same accuracy, X% less memory/energy" story.
    """
    hidden_size = int(solution[0])

    error, model = train_and_get_error(hidden_size, X_train, y_train, X_val, y_val, device=device)
    memory = count_params(model)
    macs = estimate_macs(X_train.shape[2], hidden_size, seq_len)

    # Rough normalization so the three terms are comparable -- recalibrate
    # once you have real hardware numbers from October.
    norm_memory = memory / 50000
    norm_latency = macs / 1_000_000

    fitness = alpha * error + beta * norm_memory + gamma * norm_latency
    return fitness


def run_deployment_aware_gwo(X_train, y_train, X_val, y_val, seq_len, epoch=15, pop_size=8, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running GWO tuning on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    def fitness_wrapper(solution):
        return deployment_aware_fitness(solution, X_train, y_train, X_val, y_val, seq_len, device=device)

    problem = {
        "obj_func": fitness_wrapper,
        "bounds": FloatVar(lb=[8], ub=[128]),  # search over FastGRNN hidden_size
        "minmax": "min",
    }
    optimizer = GWO.OriginalGWO(epoch=epoch, pop_size=pop_size)
    best = optimizer.solve(problem)
    print("Best hidden_size found:", int(best.solution[0]))
    print("Best fitness (lower is better):", best.target.fitness)
    return best


if __name__ == "__main__":
    print("This module expects X_train, y_train, X_val, y_val as (N, seq_len, n_features) arrays.")
    print("Wire it up once Person B's data loader produces SEQUENTIAL (not flattened) features --")
    print("FastGRNN needs a time dimension, unlike the Week 1 Random Forest baseline.")
