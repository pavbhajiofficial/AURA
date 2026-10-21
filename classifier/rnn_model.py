"""
classifier/rnn_model.py

Basic PyTorch LSTM classifier -- a stepping stone between the Random
Forest baseline and FastGRNN. Easier to debug than FastGRNN if something's
wrong with your data shapes, since it's plain PyTorch with no external
library involved.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
try:
    from training_utils import balanced_class_weights, get_device
except ImportError:
    from classifier.training_utils import balanced_class_weights, get_device


class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_classes=2):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])  # use the last timestep's output


def train_rnn(X, y, hidden_size=32, epochs=200, lr=0.01, seed=0, device=None):
    device = get_device(device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    stratify = y if y.sum() > 1 and (len(y) - y.sum()) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model = SimpleRNN(input_size=X.shape[2], hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(y_train, device=device))

    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)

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
    device = get_device()
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    X = np.load("data_pipeline/features_out/X_seq.npy")
    y = np.load("data_pipeline/features_out/y.npy")

    model, X_test, y_test = train_rnn(X, y, device=device)

    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()
    accuracy = (preds == y_test).mean()
    print(f"RNN test accuracy: {accuracy:.3f}")

    import os
    os.makedirs("classifier/saved_models", exist_ok=True)
    torch.save(model.state_dict(), "classifier/saved_models/rnn_model.pt")
    np.save("classifier/saved_models/X_test_seq.npy", X_test)
    np.save("classifier/saved_models/y_test_seq.npy", y_test)
    print("Saved model + test set to classifier/saved_models/")
