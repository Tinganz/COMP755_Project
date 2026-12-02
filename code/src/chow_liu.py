"""Pairwise-available Chow--Liu tree for five-state firm characteristics."""

from __future__ import annotations

import numpy as np


def fit_tree(z: np.ndarray, observed: np.ndarray, train_rows: np.ndarray,
             root: int, alpha: float = 0.5) -> dict:
    """Fit an MI tree and normalized local tables using observed training pairs."""
    if alpha <= 0:
        raise ValueError("Positive pseudocounts keep held-out likelihood finite.")
    x = np.asarray(z[train_rows], dtype=np.int8)
    r = np.asarray(observed[train_rows], dtype=bool)
    n, d = x.shape
    if r.shape != x.shape or not 0 <= root < d:
        raise ValueError("Invalid training arrays or root index.")
    if np.any(x[r] < 0) or np.any(x[r] > 4) or np.any(x[~r] != -1):
        raise ValueError("Expected observed categories 0..4 and missing sentinel -1.")

    marginal_counts = np.zeros((d, 5), dtype=np.int64)
    pair_counts = np.zeros((d, d, 5, 5), dtype=np.int64)
    pair_rows = np.zeros((d, d), dtype=np.int64)
    mi = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        marginal_counts[j] = np.bincount(x[r[:, j], j], minlength=5)
        for k in range(j + 1, d):
            both = r[:, j] & r[:, k]
            count = np.bincount(5 * x[both, j].astype(np.int64)
                                + x[both, k], minlength=25).reshape(5, 5)
            pair_counts[j, k], pair_counts[k, j] = count, count.T
            pair_rows[j, k] = pair_rows[k, j] = int(both.sum())
            p = (count + alpha) / (count.sum() + 25 * alpha)
            p_j, p_k = p.sum(axis=1), p.sum(axis=0)
            weight = float(np.sum(p * np.log(p / (p_j[:, None] * p_k[None, :]))))
            mi[j, k] = mi[k, j] = max(weight, 0.0)

    # Prim's maximum-spanning-tree algorithm; the root and tie break are fixed.
    parents = np.full(d, -1, dtype=np.int16)
    order = [root]
    selected = np.zeros(d, dtype=bool)
    selected[root] = True
    for _ in range(d - 1):
        best_weight, best_parent, best_child = -np.inf, -1, -1
        for parent in order:
            for child in range(d):
                if selected[child]:
                    continue
                weight = mi[parent, child]
                if weight > best_weight + 1e-14 or (
                        abs(weight - best_weight) <= 1e-14
                        and (parent, child) < (best_parent, best_child)):
                    best_weight, best_parent, best_child = weight, parent, child
        parents[best_child] = best_parent
        selected[best_child] = True
        order.append(best_child)

    root_prob = marginal_counts[root] + alpha
    root_prob = root_prob / root_prob.sum()
    marginal_prob = marginal_counts + alpha
    marginal_prob = marginal_prob / marginal_prob.sum(axis=1, keepdims=True)
    cpt = np.ones((d, 5, 5), dtype=np.float64)
    for child in order[1:]:
        counts = pair_counts[parents[child], child] + alpha
        cpt[child] = counts / counts.sum(axis=1, keepdims=True)
    return dict(root=int(root), parents=parents, order=np.asarray(order),
                root_prob=root_prob, cpt=cpt, marginal_prob=marginal_prob,
                mi=mi, pair_rows=pair_rows, alpha=float(alpha),
                training_rows=int(n))


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    return np.squeeze(maximum + np.log(np.exp(values - maximum).sum(
        axis=axis, keepdims=True)), axis=axis)


def log_probability(model: dict, evidence: np.ndarray,
                    batch_size: int = 2048) -> np.ndarray:
    """Exactly sum over -1 categories by upward tree message passing."""
    data = np.asarray(evidence)
    d = len(model["parents"])
    if data.ndim != 2 or data.shape[1] != d:
        raise ValueError("Evidence must have one column per characteristic.")
    if np.any((data < -1) | (data > 4)):
        raise ValueError("Evidence values must be -1 or categories 0..4.")
    children = [[] for _ in range(d)]
    for child, parent in enumerate(model["parents"]):
        if parent >= 0:
            children[parent].append(child)
    log_root = np.log(model["root_prob"])
    log_cpt = np.log(model["cpt"])
    categories = np.arange(5)
    scores = np.empty(len(data), dtype=np.float64)
    for start in range(0, len(data), batch_size):
        stop = min(start + batch_size, len(data))
        batch = data[start:stop]
        messages = [None] * d
        for node in model["order"][::-1]:
            known = batch[:, node] >= 0
            state = np.where(known[:, None],
                             np.where(batch[:, node, None] == categories, 0.0, -np.inf),
                             0.0)
            for child in children[node]:
                state = state + messages[child]
            if node == model["root"]:
                scores[start:stop] = _logsumexp(state + log_root[None, :], 1)
            else:
                messages[node] = _logsumexp(
                    log_cpt[node][None, :, :] + state[:, None, :], 2)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite tree log probability.")
    return scores
