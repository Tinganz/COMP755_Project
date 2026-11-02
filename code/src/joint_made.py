"""Joint mask/value MADE for partially observed five-category characteristics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .made_pilot import MaskedLinear, category_nll


N = 45
K = 5


class JointMADE(nn.Module):
    """For each value order, p(M, Z) = p(M) p(Z | M)."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mask_input = MaskedLinear(N, hidden_dim)
        self.mask_output = MaskedLinear(hidden_dim, N)
        self.value_input = MaskedLinear(N + N * K, hidden_dim)
        self.value_output = MaskedLinear(hidden_dim, N * K)

        # The mask branch uses one fixed autoregressive order.
        m_degree = torch.arange(1, N + 1)
        m_hidden = torch.arange(hidden_dim) % (N - 1) + 1
        self.mask_input.set_mask(m_hidden[:, None] >= m_degree[None, :])
        self.mask_output.set_mask(m_degree[:, None] > m_hidden[None, :])
        self.set_order(np.arange(N))

    @torch.no_grad()
    def set_order(self, order: np.ndarray) -> None:
        order = np.asarray(order, dtype=np.int64)
        if order.shape != (N,) or not np.array_equal(np.sort(order), np.arange(N)):
            raise ValueError("Value order must permute the 45 characteristics")
        position = np.empty(N, dtype=np.int64)
        position[order] = np.arange(N)
        z_degree = torch.as_tensor(np.repeat(position + 1, K))
        input_degree = torch.cat((torch.zeros(N, dtype=torch.int64), z_degree))
        # Degree zero nodes pass the fully observed mask to even the first Z output.
        hidden_degree = torch.arange(self.hidden_dim) % N
        self.value_input.set_mask(hidden_degree[:, None] >= input_degree[None, :])
        self.value_output.set_mask(z_degree[:, None] > hidden_degree[None, :])

    def mask_logits(self, observed: torch.Tensor) -> torch.Tensor:
        return self.mask_output(F.relu(self.mask_input(observed.float())))

    def value_logits(self, x_onehot: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        features = torch.cat((observed.float(), x_onehot), dim=1)
        return self.value_output(F.relu(self.value_input(features))).reshape(-1, N, K)

    def forward(self, x_onehot: torch.Tensor, observed: torch.Tensor):
        return self.mask_logits(observed), self.value_logits(x_onehot, observed)


def _batch(x, z, observed, ids, device):
    features = torch.as_tensor(np.asarray(x[ids], dtype=np.float32), device=device)
    labels = torch.as_tensor(np.asarray(z[ids], dtype=np.int64), device=device)
    mask = torch.as_tensor(np.asarray(observed[ids], dtype=np.float32), device=device)
    return features, labels, mask


def train_epoch(model, optimizer, x, z, observed, groups, rng, device,
                batch_size: int = 256, update_rows: int = 1024) -> float:
    """Use one observed-first value order per same-pattern batch."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulated = total_rows = 0
    loss_total = 0.0

    def update():
        nonlocal accumulated
        if accumulated == 0:
            return
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(accumulated)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0

    for group_number in rng.permutation(len(groups)):
        group = rng.permutation(groups[group_number])
        for start in range(0, len(group), batch_size):
            ids = group[start:start + batch_size]
            pattern = observed[ids[0]].astype(bool)
            if not np.all(observed[ids] == pattern):
                raise AssertionError("A batch contains different natural masks")
            order = np.r_[rng.permutation(np.flatnonzero(pattern)),
                          rng.permutation(np.flatnonzero(~pattern))]
            model.set_order(order)
            features, labels, mask = _batch(x, z, observed, ids, device)
            mask_logits, value_logits = model(features, mask)
            mask_nll = F.binary_cross_entropy_with_logits(
                mask_logits, mask, reduction="none").sum(dim=1)
            value_nll = category_nll(value_logits, labels).sum(dim=1)
            loss = (mask_nll + value_nll).sum()
            loss.backward()
            loss_total += loss.item()
            total_rows += len(ids)
            accumulated += len(ids)
            if accumulated >= update_rows:
                update()
    update()
    return loss_total / total_rows


@torch.no_grad()
def observed_nll_rows(model, x, z, observed, row_ids, groups, device,
                      batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Return mask and observed-value NLL per row, aligned with sorted row_ids."""
    if not len(row_ids) or not np.all(row_ids[1:] > row_ids[:-1]):
        raise ValueError("row_ids must be nonempty, sorted, and unique")
    model.eval()
    mask_scores = np.empty(len(row_ids), dtype=np.float64)
    value_scores = np.empty(len(row_ids), dtype=np.float64)
    for group in groups:
        pattern = observed[group[0]].astype(bool)
        model.set_order(np.r_[np.flatnonzero(pattern), np.flatnonzero(~pattern)])
        for start in range(0, len(group), batch_size):
            ids = group[start:start + batch_size]
            positions = np.searchsorted(row_ids, ids)
            features, labels, mask = _batch(x, z, observed, ids, device)
            mask_logits, value_logits = model(features, mask)
            mask_scores[positions] = F.binary_cross_entropy_with_logits(
                mask_logits, mask, reduction="none").sum(dim=1).cpu().numpy()
            value_scores[positions] = category_nll(value_logits, labels).sum(dim=1).cpu().numpy()
    return mask_scores, value_scores


@torch.no_grad()
def conditional_nll_resumable(model, x, z, observed, row_ids, hidden, device,
                              cache_path: Path, order_seed: int,
                              mask_mode: str = "natural", chunk_size: int = 1000) -> np.ndarray:
    """Score known artificial targets with natural or simulated mask context."""
    if mask_mode not in {"natural", "simulated"}:
        raise ValueError("mask_mode must be natural or simulated")
    if hidden.shape != (len(row_ids), N):
        raise ValueError("Artificial masks must align with row_ids")
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        scores = np.load(cache_path, mmap_mode="r+", allow_pickle=False)
        if scores.shape != (len(row_ids),) or scores.dtype != np.float64:
            raise ValueError("Incompatible score cache")
    else:
        scores = np.lib.format.open_memmap(
            cache_path, mode="w+", dtype=np.float64, shape=(len(row_ids),))
        scores[:] = np.nan
        scores.flush()
    model.eval()
    for start in range(0, len(row_ids), chunk_size):
        stop = min(start + chunk_size, len(row_ids))
        if np.isfinite(scores[start:stop]).all():
            continue
        rng = np.random.default_rng(order_seed + start)
        for k in range(start, stop):
            row_id = row_ids[k]
            natural = observed[row_id].astype(bool)
            target = hidden[k].astype(bool)
            if not target.any() or np.any(target & ~natural):
                raise ValueError("Targets must be nonempty and naturally observed")
            visible = natural & ~target
            order = np.r_[rng.permutation(np.flatnonzero(visible)),
                          rng.permutation(np.flatnonzero(target)),
                          rng.permutation(np.flatnonzero(~natural))]
            model.set_order(order)
            features, labels, _ = _batch(x, z, observed, np.array([row_id]), device)
            context = natural if mask_mode == "natural" else visible
            context = torch.as_tensor(context[None, :], dtype=torch.float32, device=device)
            terms = category_nll(model.value_logits(features, context), labels)
            scores[k] = terms[0, torch.as_tensor(np.flatnonzero(target), device=device)].sum().item() / target.sum()
        scores.flush()
        print(f"{mask_mode}: scored {stop:,}/{len(row_ids):,} queries", flush=True)
    return np.asarray(scores)
