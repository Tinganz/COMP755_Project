"""Load the project's binary density-estimation benchmarks.

RCV1 article labels and Retail transactions are genuine binary variables.
The finance panel remains a separate categorical/missing-data pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse


def load_binary_benchmark(name: str, split: str, project_root: str | Path,
                          *, dense: bool = True) -> dict:
    """Return X, feature_names, and sample_ids for a named fixed split.

    ``dense=True`` returns a uint8 NumPy array suitable for Bernoulli MADE.
    ``dense=False`` keeps RCV1 as CSR; Retail is dense in either case.
    Retail has no published article/transaction IDs, so its sample_ids are
    stable synthetic row identifiers across its three source split files.
    """
    if split not in ("train", "validation", "test"):
        raise ValueError("split must be train, validation, or test")
    root = Path(project_root)

    if name in ("rcv1", "rcv1_topics"):
        folder = root / "data1"
        matrix = sparse.load_npz(folder / "rcv1_topics.npz").tocsr()
        with np.load(folder / "split_indices.npz", allow_pickle=False) as saved:
            indices = saved[split].copy()
        names = np.load(folder / "topic_names.npy", allow_pickle=False)
        article_ids = np.load(folder / "article_ids.npy", allow_pickle=False)
        x = matrix[indices]
        if dense:
            x = x.toarray().astype(np.uint8, copy=False)
        return {"X": x, "feature_names": names,
                "sample_ids": article_ids[indices], "row_indices": indices}

    if name in ("tretail", "retail"):
        folder = root / "data2"
        source_split = "valid" if split == "validation" else split
        x = np.loadtxt(folder / f"tretail.{source_split}.data", delimiter=",",
                       dtype=np.uint8)
        if x.ndim != 2 or x.shape[1] != 135 or not np.isin(x, (0, 1)).all():
            raise ValueError("Retail data have unexpected shape or values")
        offsets = {"train": 0, "validation": 22041, "test": 22041 + 2938}
        indices = np.arange(offsets[split], offsets[split] + len(x), dtype=np.int64)
        names = np.asarray([f"item_{j + 1:03d}" for j in range(x.shape[1])])
        return {"X": x, "feature_names": names,
                "sample_ids": indices, "row_indices": indices}

    raise ValueError(f"Unknown binary benchmark: {name}")
