import numpy as np
import torch


def get_device(device=None):
    if device is not None:
        return torch.device(device) if isinstance(device, str) else device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def balanced_class_weights(y, num_classes=2, device=None):
    counts = np.bincount(np.asarray(y, dtype=int), minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0
    weights = len(y) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)