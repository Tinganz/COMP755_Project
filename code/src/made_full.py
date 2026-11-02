"""Reusable full-sample MADE scoring and checkpoint helpers."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from .made_pilot import category_nll, conditional_nll


def atomic_torch_save(payload: dict, path: Path) -> None:
    """Write a checkpoint without exposing a partially written destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def observed_nll_rows(
    model,
    x: np.ndarray,
    z: np.ndarray,
    observed: np.ndarray,
    row_ids: np.ndarray,
    groups: list[np.ndarray],
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Return observed NLL per characteristic, aligned with sorted row_ids."""
    if len(row_ids) == 0 or not np.all(row_ids[1:] > row_ids[:-1]):
        raise ValueError("row_ids must be nonempty, sorted, and unique")
    model.eval()
    scores = np.empty(len(row_ids), dtype=np.float64)
    for group in groups:
        pattern = observed[group[0]].astype(bool)
        order = np.r_[np.flatnonzero(pattern), np.flatnonzero(~pattern)]
        model.set_order(order)
        for start in range(0, len(group), batch_size):
            ids = group[start : start + batch_size]
            positions = np.searchsorted(row_ids, ids)
            if not np.array_equal(row_ids[positions], ids):
                raise AssertionError("A group contains a row outside row_ids")
            features = torch.as_tensor(np.asarray(x[ids], dtype=np.float32), device=device)
            labels = torch.as_tensor(np.asarray(z[ids], dtype=np.int64), device=device)
            nll = category_nll(model(features), labels)
            scores[positions] = (nll.sum(dim=1) / pattern.sum()).cpu().numpy()
    return scores


def conditional_nll_resumable(
    model,
    x: np.ndarray,
    z: np.ndarray,
    observed: np.ndarray,
    row_ids: np.ndarray,
    hidden: np.ndarray,
    device: torch.device,
    cache_path: Path,
    order_seed: int,
    chunk_size: int = 1000,
) -> np.ndarray:
    """Score every query, flushing chunks so an interrupted run can resume."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if hidden.shape != (len(row_ids), 45):
        raise ValueError("hidden masks must align with row_ids")
    if cache_path.exists():
        scores = np.load(cache_path, mmap_mode="r+", allow_pickle=False)
        if scores.shape != (len(row_ids),) or scores.dtype != np.float64:
            raise ValueError(f"Incompatible score cache: {cache_path}")
    else:
        scores = np.lib.format.open_memmap(
            cache_path, mode="w+", dtype=np.float64, shape=(len(row_ids),)
        )
        scores[:] = np.nan
        scores.flush()
    for start in range(0, len(row_ids), chunk_size):
        stop = min(start + chunk_size, len(row_ids))
        if np.isfinite(scores[start:stop]).all():
            continue
        scores[start:stop] = conditional_nll(
            model, x, z, observed, row_ids[start:stop], hidden[start:stop],
            device, order_seed=order_seed + start,
        )
        scores.flush()
        print(f"Scored {stop:,}/{len(row_ids):,} conditional queries", flush=True)
    return np.asarray(scores)
