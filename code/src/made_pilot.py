"""Small, group-aware MADE pilot for partially observed firm characteristics."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


N_CHARACTERISTICS = 45
N_CATEGORIES = 5


def observation_keys(observed: np.ndarray) -> np.ndarray:
    """Return a compact, comparable key for each 45-characteristic mask."""
    packed = np.ascontiguousarray(
        np.packbits(np.asarray(observed, dtype=np.uint8), axis=1)
    )
    return packed.view(np.dtype((np.void, packed.shape[1]))).ravel()


def select_pilot_rows(
    observed: np.ndarray,
    split: np.ndarray,
    top_k: int,
    limits: dict[str, int],
    seed: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Choose common training-period patterns, then sample within each time split."""
    keys = observation_keys(observed)
    patterns, counts = np.unique(keys[split == "train"], return_counts=True)
    top = patterns[np.argsort(-counts, kind="stable")[:top_k]]
    rng = np.random.default_rng(seed)
    rows = {}
    for part in ("train", "validation", "test"):
        eligible = np.flatnonzero((split == part) & np.isin(keys, top))
        limit = limits[part]
        if len(eligible) > limit:
            eligible = rng.choice(eligible, size=limit, replace=False)
        rows[part] = np.sort(eligible)
    return rows, keys, top


def grouped_rows(row_ids: np.ndarray, keys: np.ndarray) -> list[np.ndarray]:
    """Group selected row IDs by identical natural-observation patterns."""
    _, inverse = np.unique(keys[row_ids], return_inverse=True)
    return [row_ids[inverse == group] for group in range(inverse.max() + 1)]


class MaskedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features)
        self.register_buffer("mask", torch.ones(out_features, in_features))

    def set_mask(self, mask: torch.Tensor) -> None:
        self.mask.copy_(mask.to(device=self.mask.device, dtype=self.mask.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)


class CategoricalMADE(nn.Module):
    """One-hidden-layer MADE with a five-class output for each characteristic."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        width = N_CHARACTERISTICS * N_CATEGORIES
        self.hidden_dim = hidden_dim
        self.input_layer = MaskedLinear(width, hidden_dim)
        self.output_layer = MaskedLinear(hidden_dim, width)
        self.set_order(np.arange(N_CHARACTERISTICS))

    @torch.no_grad()
    def set_order(self, order: np.ndarray) -> None:
        order = np.asarray(order, dtype=np.int64)
        if order.shape != (N_CHARACTERISTICS,) or not np.array_equal(
            np.sort(order), np.arange(N_CHARACTERISTICS)
        ):
            raise ValueError("order must permute the 45 characteristics")
        position = np.empty(N_CHARACTERISTICS, dtype=np.int64)
        position[order] = np.arange(N_CHARACTERISTICS)
        input_degree = torch.as_tensor(np.repeat(position + 1, N_CATEGORIES))
        hidden_degree = torch.arange(self.hidden_dim) % (N_CHARACTERISTICS - 1) + 1
        self.input_layer.set_mask(hidden_degree[:, None] >= input_degree[None, :])
        self.output_layer.set_mask(input_degree[:, None] > hidden_degree[None, :])

    def forward(self, x_onehot: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.input_layer(x_onehot))
        return self.output_layer(h).reshape(-1, N_CHARACTERISTICS, N_CATEGORIES)


def category_nll(logits: torch.Tensor, categories: torch.Tensor) -> torch.Tensor:
    """Per-characteristic NLL; missing labels contribute exactly zero."""
    labels = categories.clamp(min=0).long()
    log_prob = F.log_softmax(logits, dim=-1)
    nll = -log_prob.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return nll * (categories >= 0)


def _batch(x: np.ndarray, z: np.ndarray, ids: np.ndarray, device: torch.device):
    features = torch.as_tensor(np.asarray(x[ids], dtype=np.float32), device=device)
    labels = torch.as_tensor(np.asarray(z[ids], dtype=np.int64), device=device)
    return features, labels


def train_epoch(
    model: CategoricalMADE,
    optimizer: torch.optim.Optimizer,
    x: np.ndarray,
    z: np.ndarray,
    observed: np.ndarray,
    groups: list[np.ndarray],
    rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 256,
    update_rows: int = 1024,
) -> float:
    """Train each pattern with observed characteristics first; weight rows equally."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulated_rows = 0
    total_loss = 0.0
    total_rows = 0

    def update() -> None:
        nonlocal accumulated_rows
        if not accumulated_rows:
            return
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(accumulated_rows)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        accumulated_rows = 0

    for group_number in rng.permutation(len(groups)):
        group = rng.permutation(groups[group_number])
        for start in range(0, len(group), batch_size):
            ids = group[start : start + batch_size]
            pattern = observed[ids[0]].astype(bool)
            if not np.all(observed[ids] == pattern):
                raise AssertionError("A batch contains multiple observation patterns")
            order = np.r_[rng.permutation(np.flatnonzero(pattern)),
                          rng.permutation(np.flatnonzero(~pattern))]
            model.set_order(order)
            features, labels = _batch(x, z, ids, device)
            loss = category_nll(model(features), labels).sum()
            loss.backward()
            total_loss += loss.item()
            total_rows += len(ids)
            accumulated_rows += len(ids)
            if accumulated_rows >= update_rows:
                update()
    update()
    return total_loss / total_rows


@torch.no_grad()
def observed_nll(
    model: CategoricalMADE,
    x: np.ndarray,
    z: np.ndarray,
    observed: np.ndarray,
    groups: list[np.ndarray],
    device: torch.device,
    batch_size: int = 1024,
) -> float:
    """Mean row-level observed NLL per observed characteristic."""
    model.eval()
    score_sum = 0.0
    n_rows = 0
    for group in groups:
        pattern = observed[group[0]].astype(bool)
        order = np.r_[np.flatnonzero(pattern), np.flatnonzero(~pattern)]
        model.set_order(order)
        for start in range(0, len(group), batch_size):
            ids = group[start : start + batch_size]
            features, labels = _batch(x, z, ids, device)
            nll = category_nll(model(features), labels)
            score_sum += (nll.sum(dim=1) / pattern.sum()).sum().item()
            n_rows += len(ids)
    return score_sum / n_rows


@torch.no_grad()
def complete_nll(
    model: CategoricalMADE,
    x: np.ndarray,
    z: np.ndarray,
    row_ids: np.ndarray,
    order: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> float:
    """Mean full-vector NLL per characteristic on complete records."""
    model.eval()
    model.set_order(order)
    score_sum = 0.0
    for start in range(0, len(row_ids), batch_size):
        ids = row_ids[start : start + batch_size]
        features, labels = _batch(x, z, ids, device)
        if (labels < 0).any():
            raise ValueError("complete_nll requires fully observed records")
        score_sum += category_nll(model(features), labels).sum().item()
    return score_sum / (len(row_ids) * N_CHARACTERISTICS)


@torch.no_grad()
def conditional_nll(
    model: CategoricalMADE,
    x: np.ndarray,
    z: np.ndarray,
    observed: np.ndarray,
    row_ids: np.ndarray,
    hidden: np.ndarray,
    device: torch.device,
    order_seed: int,
) -> np.ndarray:
    """Joint conditional NLL per hidden characteristic on known targets."""
    if hidden.shape != (len(row_ids), N_CHARACTERISTICS):
        raise ValueError("Artificial masks must align with row_ids")
    model.eval()
    rng = np.random.default_rng(order_seed)
    scores = np.empty(len(row_ids), dtype=np.float64)
    for k, row_id in enumerate(row_ids):
        natural = observed[row_id].astype(bool)
        target = hidden[k].astype(bool)
        if not target.any() or np.any(target & ~natural):
            raise ValueError("Targets must be originally observed and nonempty")
        visible = natural & ~target
        order = np.r_[rng.permutation(np.flatnonzero(visible)),
                      rng.permutation(np.flatnonzero(target)),
                      rng.permutation(np.flatnonzero(~natural))]
        model.set_order(order)
        features, labels = _batch(x, z, np.array([row_id]), device)
        terms = category_nll(model(features), labels)
        target_index = torch.as_tensor(np.flatnonzero(target), device=device)
        scores[k] = terms[0, target_index].sum().item() / target.sum()
    return scores


def quarter_cluster_ci(
    row_differences: np.ndarray,
    quarters: np.ndarray,
    draws: int = 2000,
    seed: int = 755,
) -> tuple[float, float]:
    """Percentile 95% CI for a row-weighted mean, resampling whole quarters."""
    differences = np.asarray(row_differences, dtype=np.float64)
    quarter_labels = np.asarray(quarters)
    if differences.ndim != 1 or quarter_labels.shape != differences.shape:
        raise ValueError("Differences and quarters must be aligned one-dimensional arrays")
    if len(differences) == 0 or draws < 1:
        raise ValueError("At least one row and one bootstrap draw are required")
    unique_quarters, quarter_index = np.unique(quarter_labels, return_inverse=True)
    sums = np.bincount(quarter_index, weights=differences)
    counts = np.bincount(quarter_index)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(unique_quarters), size=(draws, len(unique_quarters)))
    means = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())
