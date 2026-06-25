"""Canonical label maps and metadata for the encoder classifier."""

from __future__ import annotations

LABEL_LISTS: dict[str, list[str]] = {
    "promise_status":        ["Yes", "No"],
    "verification_timeline": ["already", "within_2_years", "between_2_and_5_years",
                               "more_than_5_years", "N/A"],
    "evidence_status":       ["Yes", "No", "N/A"],
    "evidence_quality":      ["Clear", "Not Clear", "Misleading", "N/A"],
}

LABEL_TO_IDX: dict[str, dict[str, int]] = {
    field: {lbl: i for i, lbl in enumerate(lst)}
    for field, lst in LABEL_LISTS.items()
}

IDX_TO_LABEL: dict[str, dict[int, str]] = {
    field: {i: lbl for i, lbl in enumerate(lst)}
    for field, lst in LABEL_LISTS.items()
}

NUM_CLASSES: dict[str, int] = {field: len(lst) for field, lst in LABEL_LISTS.items()}

FIELD_WEIGHTS: dict[str, float] = {
    "promise_status":        0.20,
    "verification_timeline": 0.15,
    "evidence_status":       0.30,
    "evidence_quality":      0.35,
}

FIELDS = list(LABEL_LISTS.keys())
