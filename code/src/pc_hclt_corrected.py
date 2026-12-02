"""Build a categorical HCLT with explicit parent-dependent transitions.

SPFlow 1.1.0's ``learn_hclt_categorical(init='random')`` creates child sums
with one output channel. This builder gives every child-to-parent transition
``hidden_states`` output channels, so the parent state can affect the message.
"""

from __future__ import annotations

import numpy as np
import torch

from spflow.meta import Scope
from spflow.modules.leaves import Categorical
from spflow.modules.products import ElementwiseProduct
from spflow.modules.sums import Sum


def build_hclt(edges, n_features: int, hidden_states: int, n_categories: int = 5):
    """Return a normalized, single-tree HCLT and its transition modules."""
    if hidden_states < 1 or n_categories < 2 or len(edges) != n_features - 1:
        raise ValueError("Invalid HCLT dimensions or number of tree edges")
    adjacency = [[] for _ in range(n_features)]
    for a, b in edges:
        a, b = int(a), int(b)
        if not (0 <= a < n_features and 0 <= b < n_features) or a == b:
            raise ValueError("Invalid tree edge")
        adjacency[a].append(b)
        adjacency[b].append(a)
    for neighbours in adjacency:
        neighbours.sort()
    visited = set()
    transitions = []

    def subtree(node: int, parent: int):
        if node in visited:
            raise ValueError("Edges contain a cycle")
        visited.add(node)
        emission = Categorical(scope=Scope([node]), out_channels=hidden_states,
                               K=n_categories)
        parts = [emission]
        for child in adjacency[node]:
            if child == parent:
                continue
            child_subtree = subtree(child, node)
            # Sum weights have shape (features, child states, parent states, repetitions).
            # A diagonal component keeps distinct parent states distinct at initialization.
            noise = torch.rand(hidden_states, hidden_states)
            noise = noise / noise.sum(dim=0, keepdim=True)
            transition_weights = 0.7 * torch.eye(hidden_states) + 0.3 * noise
            transition = Sum(inputs=child_subtree,
                             weights=transition_weights[None, :, :, None])
            if transition.out_shape.channels != hidden_states:
                raise AssertionError("A child transition lost the parent-state channel")
            transitions.append((node, child, transition))
            parts.append(transition)
        return emission if len(parts) == 1 else ElementwiseProduct(inputs=parts)

    root_subtree = subtree(0, -1)
    if len(visited) != n_features or len(transitions) != n_features - 1:
        raise ValueError("Edges do not form a spanning tree")
    prior = torch.rand(1, hidden_states, 1, 1) + 0.1
    prior = prior / prior.sum(dim=1, keepdim=True)
    model = Sum(inputs=root_subtree, weights=prior)
    if model.out_shape.channels != 1:
        raise AssertionError("The model must return one joint probability")
    return model, transitions


def pair_mutual_information(model, first: int, second: int, n_features: int,
                            device: torch.device) -> float:
    """Compute model-implied MI for one five-category pair by marginal queries."""
    from src.pc_hclt import score_rows

    evidence = np.full((25, n_features), np.nan, dtype=np.float32)
    evidence[:, first] = np.repeat(np.arange(5), 5)
    evidence[:, second] = np.tile(np.arange(5), 5)
    joint = np.exp(score_rows(model, evidence, device)).reshape(5, 5)
    if not np.isclose(joint.sum(), 1.0, atol=2e-5):
        raise AssertionError("Pair marginal is not normalized")
    marginal_product = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
    return float(np.sum(joint * np.log(joint / marginal_product)))
