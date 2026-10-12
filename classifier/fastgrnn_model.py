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
from training_utils import balanced_class_weights


class FastGRNNClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_classes=2):
        super().__init__()
        self.cell = FastGRNNCell(input_size, hidden_size)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.hidden_size = hidden_size

    def forward(self, x):
        batch, seq_len, _ = x.shape
        h = torch.zeros(batch, self.hidden_size)
        for t in range(seq_len):
            h = self.cell(x[:, t, :], h)  # causal -- only ever sees up to timestep t
        return self.fc(h)


def train_fastgrnn(X, y, hidden_size=32, epochs=200, lr=0.01, seed=0):
    torch.manual_seed(seed)
    stratify = y if y.sum() > 1 and (len(y) - y.sum()) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model = FastGRNNClassifier(input_size=X.shape[2], hidden_size=hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(y_train))

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)

    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = loss_fn(out, y_train_t)
        loss.backward()
        optimizer.step()
        if epoch % 25 == 0:
            print(f"Epoch {epoch}: loss = {loss.item():.4f}")

    return model, X_test, y_test


if __name__ == "__main__":
    X = np.load("data_pipeline/features_out/X_seq.npy")
    y = np.load("data_pipeline/features_out/y.npy")

    model, X_test, y_test = train_fastgrnn(X, y)

    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32)).argmax(dim=1).numpy()
    accuracy = (preds == y_test).mean()
    print(f"FastGRNN test accuracy: {accuracy:.3f}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model size: {n_params} parameters (this is your memory-footprint proxy)")

    os.makedirs("classifier/saved_models", exist_ok=True)
    torch.save(model.state_dict(), "classifier/saved_models/fastgrnn_model.pt")
    print("Saved model to classifier/saved_models/fastgrnn_model.pt")
