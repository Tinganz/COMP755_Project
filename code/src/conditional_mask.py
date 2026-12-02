"""Conditional autoregressive mask model with always-observed rank context."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .made_pilot import MaskedLinear


class ConditionalMaskMADE(nn.Module):
    """Normalized q(M_targets | context) with a fixed mask-bit order."""

    def __init__(self, context_dim: int, target_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.target_dim = target_dim
        self.input_layer = MaskedLinear(context_dim + target_dim, hidden_dim)
        self.output_layer = MaskedLinear(hidden_dim, target_dim)
        input_degree = torch.cat((torch.zeros(context_dim, dtype=torch.int64),
                                  torch.arange(1, target_dim + 1)))
        hidden_degree = torch.arange(hidden_dim) % target_dim
        output_degree = torch.arange(1, target_dim + 1)
        self.input_layer.set_mask(hidden_degree[:, None] >= input_degree[None, :])
        self.output_layer.set_mask(output_degree[:, None] > hidden_degree[None, :])

    def forward(self, context: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        features = torch.cat((context, target_mask.float()), dim=1)
        return self.output_layer(F.relu(self.input_layer(features)))


def mask_nll(model: ConditionalMaskMADE, context: torch.Tensor,
             target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(
        model(context, target), target.float(), reduction="none").sum(dim=1)


def train_epoch(model, optimizer, context: np.ndarray, target: np.ndarray,
                row_ids: np.ndarray, rng: np.random.Generator,
                device: torch.device, batch_size: int = 1024) -> float:
    model.train()
    total = 0.0
    for batch in np.array_split(rng.permutation(row_ids),
                                max(1, int(np.ceil(len(row_ids) / batch_size)))):
        c = torch.as_tensor(context[batch], device=device)
        m = torch.as_tensor(target[batch], device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = mask_nll(model, c, m).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total += loss.item() * len(batch)
    return total / len(row_ids)


@torch.no_grad()
def score_rows(model, context: np.ndarray, target: np.ndarray,
               row_ids: np.ndarray, device: torch.device,
               batch_size: int = 2048) -> np.ndarray:
    model.eval()
    scores = np.empty(len(row_ids), dtype=np.float64)
    for start in range(0, len(row_ids), batch_size):
        stop = min(start + batch_size, len(row_ids))
        ids = row_ids[start:stop]
        c = torch.as_tensor(context[ids], device=device)
        m = torch.as_tensor(target[ids], device=device)
        scores[start:stop] = mask_nll(model, c, m).cpu().numpy()
    return scores


@torch.no_grad()
def sample_masks(model, contexts: np.ndarray, device: torch.device,
                 seed: int, batch_size: int = 1024) -> np.ndarray:
    """Sample the 41 nonconstant mask bits one after another."""
    model.eval()
    rng = np.random.default_rng(seed)
    uniforms = rng.random((len(contexts), model.target_dim), dtype=np.float32)
    samples = np.empty((len(contexts), model.target_dim), dtype=np.uint8)
    for start in range(0, len(contexts), batch_size):
        stop = min(start + batch_size, len(contexts))
        c = torch.as_tensor(contexts[start:stop], device=device)
        u = torch.as_tensor(uniforms[start:stop], device=device)
        m = torch.zeros((stop - start, model.target_dim), device=device)
        for j in range(model.target_dim):
            probability = model(c, m)[:, j].sigmoid()
            m[:, j] = (u[:, j] < probability).float()
        samples[start:stop] = m.to(torch.uint8).cpu().numpy()
    return samples
