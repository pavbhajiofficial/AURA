import numpy as np
import torch


def balanced_class_weights(y, num_classes=2):
    counts = np.bincount(np.asarray(y, dtype=int), minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0
    weights = len(y) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)