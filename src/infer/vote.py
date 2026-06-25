"""Per-field majority vote across n self-consistency samples."""

from __future__ import annotations

from collections import Counter

FIELDS = ("promise_status", "verification_timeline", "evidence_status", "evidence_quality")


def majority_vote(predictions: list[dict]) -> dict:
    """Return per-field majority across a list of prediction dicts."""
    result: dict = {}
    for field in FIELDS:
        votes = [p[field] for p in predictions if field in p]
        if not votes:
            result[field] = "N/A"
            continue
        result[field] = Counter(votes).most_common(1)[0][0]
    return result
