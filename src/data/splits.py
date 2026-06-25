"""Group-stratified K-Fold splits by company (prevents company-style leakage)."""

from __future__ import annotations

from typing import Iterator

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def stratification_key(sample: dict) -> str:
    return (
        f"{sample['promise_status']}|"
        f"{sample['evidence_status']}|"
        f"{sample['evidence_quality']}"
    )


def make_splits(
    samples: list[dict],
    n_splits: int = 5,
    seed: int = 42,
) -> Iterator[tuple[list[dict], list[dict]]]:
    """Yield (train_samples, val_samples) for each fold."""
    X = np.arange(len(samples))
    groups = np.array([s["company"] for s in samples])
    y = np.array([stratification_key(s) for s in samples])

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, val_idx in sgkf.split(X, y, groups):
        train = [samples[i] for i in train_idx]
        val = [samples[i] for i in val_idx]
        yield train, val
