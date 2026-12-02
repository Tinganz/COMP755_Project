"""Small scoring and fitting helpers for the categorical HCLT pilot."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def row_log_prob(model, batch: torch.Tensor) -> torch.Tensor:
    """Return one normalized joint or marginal log probability per row."""
    values = model.log_likelihood(batch).reshape(len(batch), -1)
    if values.shape[1] != 1:
        raise ValueError(f"Expected one root log probability, got {tuple(values.shape)}")
    return values[:, 0]


@torch.no_grad()
def score_rows(model, evidence: np.ndarray, device: torch.device,
               batch_size: int = 1024) -> np.ndarray:
    """Score complete or NaN-marginalized evidence in fixed-size batches."""
    model.eval()
    scores = np.empty(len(evidence), dtype=np.float64)
    for start in range(0, len(evidence), batch_size):
        stop = min(start + batch_size, len(evidence))
        batch = torch.as_tensor(evidence[start:stop], dtype=torch.float32,
                                device=device)
        scores[start:stop] = row_log_prob(model, batch).cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("The circuit produced a non-finite log probability")
    return scores


def train_epoch(model, optimizer, evidence: np.ndarray, device: torch.device,
                batch_size: int = 1024) -> float:
    """Maximize observed-data log likelihood, marginalizing natural gaps."""
    model.train()
    loader = DataLoader(TensorDataset(torch.from_numpy(evidence)),
                        batch_size=batch_size, shuffle=True, num_workers=0)
    loss_sum = 0.0
    for (rows,) in loader:
        rows = rows.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = -row_log_prob(model, rows).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("The training loss became non-finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        loss_sum += loss.item() * len(rows)
    return loss_sum / len(evidence)
