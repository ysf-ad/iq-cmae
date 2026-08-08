"""Fit linear classifiers using only support labels and support statistics."""

import numpy as np
import torch
from torch import nn


def score(features, labels, *, shots, support_size):
    if shots != -1 and shots < 1:
        raise ValueError("Use positive shots or -1 for the entire support split")
    y = torch.tensor(labels)
    groups = [
        np.flatnonzero(y[:support_size].numpy() == j) for j in range(len(set(labels)))
    ]
    if any(len(group) < shots for group in groups):
        raise ValueError("Insufficient support samples per class. Reduce --shots.")
    trials = []
    for seed in range(1 if shots == -1 else 20):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        idx = torch.tensor(
            np.concatenate(
                [rng.permutation(g)[: shots if shots > 0 else None] for g in groups]
            )
        )
        support = features[idx]
        mu = support.mean(0)
        sd = support.std(0) + 1e-6
        x = (support - mu) / sd
        z = (features[support_size:] - mu) / sd
        layer = nn.Linear(features.size(1), len(groups))
        opt = torch.optim.SGD(layer.parameters(), lr=0.05)
        for _ in range(100):
            for j in torch.randperm(len(x)).split(64):
                opt.zero_grad()
                nn.functional.cross_entropy(layer(x[j]), y[idx[j]]).backward()
                opt.step()
        with torch.no_grad():
            matches = layer(z).argmax(1) == y[support_size:]
            trials.append(100 * matches.sum().item() / len(z))
    return trials
