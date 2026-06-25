"""Hierarchical label consistency enforcement (post-processing)."""

from __future__ import annotations


def enforce_hierarchy(pred: dict) -> dict:
    if pred.get("promise_status") == "No":
        pred["verification_timeline"] = "N/A"
        pred["evidence_status"] = "N/A"
        pred["evidence_quality"] = "N/A"
    else:
        # promise_status == "Yes" (or unknown): evidence_status must be Yes or No, never N/A
        if pred.get("evidence_status") == "N/A":
            pred["evidence_status"] = "No"
        if pred.get("evidence_status") == "No":
            pred["evidence_quality"] = "N/A"
        elif pred.get("evidence_status") == "Yes":
            # evidence_quality must be a real label, not N/A
            if pred.get("evidence_quality") == "N/A":
                pred["evidence_quality"] = "Not Clear"
    return pred
