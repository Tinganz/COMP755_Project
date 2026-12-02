"""Download and prepare RCV1-v2 topic labels, without retaining text features.

Run from the project Python interpreter with explicit output and cache folders:

    python prepare_rcv1.py --output-dir PATH --cache-dir PATH

The scikit-learn fetcher temporarily downloads text vectors to align labels
with article IDs. This script never saves or analyzes ``rcv1.data``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.datasets import fetch_rcv1


SEED = 755
SPLIT_FRACTIONS = (0.75, 0.10, 0.15)


def binary_pair_statistics(y: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Return training-set binary phi correlations and pairwise MI in nats."""
    n, d = y.shape
    counts = np.asarray(y.sum(axis=0), dtype=np.float64).ravel()
    p = counts / n
    both = (y.astype(np.int32).T @ y.astype(np.int32)).toarray().astype(np.float64) / n
    p11 = both
    p10 = p[:, None] - both
    p01 = p[None, :] - both
    p00 = 1.0 - p[:, None] - p[None, :] + both

    covariance = p11 - p[:, None] * p[None, :]
    variance = p * (1.0 - p)
    denominator = np.sqrt(variance[:, None] * variance[None, :])
    correlation = np.divide(covariance, denominator,
                            out=np.full((d, d), np.nan), where=denominator > 0)

    mi = np.zeros((d, d), dtype=np.float64)
    for observed, independent in (
        (p11, p[:, None] * p[None, :]),
        (p10, p[:, None] * (1.0 - p[None, :])),
        (p01, (1.0 - p[:, None]) * p[None, :]),
        (p00, (1.0 - p[:, None]) * (1.0 - p[None, :])),
    ):
        valid = observed > 0
        mi[valid] += observed[valid] * np.log(observed[valid] / independent[valid])
    return correlation, np.maximum(mi, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    print("Fetching RCV1-v2 with scikit-learn; text vectors are temporary.", flush=True)
    rcv1 = fetch_rcv1(data_home=str(args.cache_dir), subset="all", shuffle=False)
    y = rcv1.target.tocsr().astype(np.uint8)
    article_ids = np.asarray(rcv1.sample_id, dtype=np.uint32)
    names = np.asarray(rcv1.target_names, dtype=str)
    n, d = y.shape
    if (n, d) != (804414, 103) or article_ids.shape != (n,) or names.shape != (d,):
        raise ValueError("Unexpected RCV1 target, article ID, or topic-name dimensions")
    if np.unique(article_ids).size != n or np.unique(names).size != d:
        raise ValueError("Article IDs or topic names are duplicated")
    if not np.isin(y.data, [0, 1]).all() or not np.isfinite(y.data).all():
        raise ValueError("Topic matrix is not finite binary data")
    y.eliminate_zeros()
    if y.nnz != int(y.sum()):
        raise ValueError("Sparse target contains nonbinary entries")
    print(f"Fetched {n:,} articles, {d} topics, {y.nnz:,} positive labels.", flush=True)

    rng = np.random.default_rng(SEED)
    permutation = rng.permutation(n)
    n_train = int(round(SPLIT_FRACTIONS[0] * n))
    n_valid = int(round(SPLIT_FRACTIONS[1] * n))
    splits = {
        "train": np.sort(permutation[:n_train]),
        "validation": np.sort(permutation[n_train:n_train + n_valid]),
        "test": np.sort(permutation[n_train + n_valid:]),
    }
    if sum(len(v) for v in splits.values()) != n:
        raise AssertionError("The splits do not cover every article")

    sparse.save_npz(output / "rcv1_topics.npz", y, compressed=True)
    np.save(output / "article_ids.npy", article_ids, allow_pickle=False)
    np.save(output / "topic_names.npy", names, allow_pickle=False)
    np.savez_compressed(output / "split_indices.npz", **splits)

    split_counts = {part: np.asarray(y[indices].sum(axis=0), dtype=np.int64).ravel()
                    for part, indices in splits.items()}
    all_counts = np.asarray(y.sum(axis=0), dtype=np.int64).ravel()
    with (output / "topic_marginals.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["topic", "count_all", "p_all", "p_train", "p_validation", "p_test"])
        for j, name in enumerate(names):
            writer.writerow([name, int(all_counts[j]), all_counts[j] / n,
                             *[split_counts[part][j] / len(splits[part])
                               for part in ("train", "validation", "test")]])

    correlation, mi = binary_pair_statistics(y[splits["train"]])
    np.savez_compressed(output / "pairwise_train.npz", correlation=correlation,
                        mutual_information=mi, topic_names=names)
    upper = np.triu_indices(d, k=1)
    order = np.argsort(mi[upper])[::-1][:30]
    with (output / "top_pairs_train.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["topic_a", "topic_b", "mutual_information_nats", "phi_correlation"])
        for position in order:
            a, b = upper[0][position], upper[1][position]
            writer.writerow([names[a], names[b], float(mi[a, b]), float(correlation[a, b])])

    constant = [str(names[j]) for j in np.flatnonzero((all_counts == 0) | (all_counts == n))]
    constant_by_split = {
        part: [str(names[j]) for j in np.flatnonzero((counts == 0) | (counts == len(splits[part])))]
        for part, counts in split_counts.items()
    }
    label_count = np.diff(y.indptr)
    summary = {
        "dataset": "RCV1-v2 topic labels",
        "source": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_rcv1.html",
        "fetch_call": "fetch_rcv1(subset='all', shuffle=False)",
        "articles": n, "topics": d, "positive_entries": int(y.nnz),
        "density": float(y.nnz / (n * d)), "missing_entries": 0,
        "constant_topics": constant, "constant_topics_by_split": constant_by_split,
        "articles_with_no_topics": int((label_count == 0).sum()),
        "mean_topics_per_article": float(label_count.mean()),
        "split_strategy": "Seeded uniform random article split; 75% train, 10% validation, 15% test; indices sorted within each split; no multilabel stratification.",
        "split_seed": SEED,
        "split_counts": {part: len(indices) for part, indices in splits.items()},
        "split_density": {part: float(split_counts[part].sum() / (len(indices) * d))
                          for part, indices in splits.items()},
        "official_lyrl2004_train_rows": 23149,
        "pairwise_statistics_population": "training split only",
        "pairwise_correlation": "Pearson/phi coefficient for binary indicators; NaN if a variable is constant",
        "pairwise_mutual_information": "Empirical two-variable MI in natural-log units; no smoothing",
        "text_features_saved": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# RCV1-v2 topic-label benchmark\n\n"
        "Source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_rcv1.html\n\n"
        "`rcv1_topics.npz` is the 804,414-by-103 binary CSR topic-label matrix. "
        "`article_ids.npy` and `topic_names.npy` preserve the corresponding scikit-learn order. "
        "No 47,236-dimensional text features are retained.\n\n"
        "`split_indices.npz` contains zero-based row indices for train, validation, and test. "
        "A fixed NumPy seed of 755 uniformly assigns 75%/10%/15% of articles, "
        "then sorts indices within each split. This is an i.i.d. benchmark split, "
        "not the original LYRL2004 chronological train/test split (23,149/781,265). "
        "No article timestamps are supplied by `fetch_rcv1`, so do not interpret "
        "this experiment as an out-of-time forecast.\n\n"
        "`topic_marginals.csv` reports probabilities by split. "
        "`pairwise_train.npz` stores 103-by-103 phi correlations and mutual information "
        "in nats, both computed from training articles only; `top_pairs_train.csv` "
        "lists the 30 strongest training pairs by MI. "
        "Use validation for model selection and keep test articles for final evaluation. "
        "The exceptionally rare GMIL topic has five positive articles, all assigned "
        "to training by this fixed random split; it is constant zero in validation "
        "and test, but no topic is constant in the full corpus.\n",
        encoding="utf-8",
    )
    print("Saved topic matrix, IDs, names, splits, and descriptive statistics.", flush=True)


if __name__ == "__main__":
    main()
