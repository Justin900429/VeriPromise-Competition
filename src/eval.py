"""Weighted macro-F1 evaluation for VeriPromiseESG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.metrics import classification_report, f1_score

FIELD_WEIGHTS = {
    "promise_status": 0.20,
    "verification_timeline": 0.15,
    "evidence_status": 0.30,
    "evidence_quality": 0.35,
}

FIELDS = list(FIELD_WEIGHTS.keys())


def evaluate_hybrid(
    gt: list[dict],
    preds: list[dict],
) -> dict:
    assert len(gt) == len(preds), f"Length mismatch: {len(gt)} vs {len(preds)}"

    id_to_gt = {s["id"]: s for s in gt}
    id_to_pred = {s["id"]: s for s in preds}

    common_ids = sorted(set(id_to_gt) & set(id_to_pred))
    if not common_ids:
        raise ValueError("No common IDs between gt and preds")

    results: dict = {"per_field": {}, "final_weighted_score": 0.0}
    weighted_sum = 0.0

    for field in FIELDS:
        y_true = [id_to_gt[i][field] for i in common_ids]
        y_pred = [id_to_pred[i][field] for i in common_ids]

        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
        report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)

        results["per_field"][field] = {
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "weight": FIELD_WEIGHTS[field],
            "weighted_contribution": macro_f1 * FIELD_WEIGHTS[field],
            "classification_report": report,
        }
        weighted_sum += macro_f1 * FIELD_WEIGHTS[field]

    results["final_weighted_score"] = weighted_sum
    return results


def print_report(results: dict) -> None:
    for field, info in results["per_field"].items():
        print(f"\n{'='*50}")
        print(f"Field: {field}  (weight={info['weight']:.2f})")
        print(f"  Macro-F1:  {info['macro_f1']:.4f}")
        print(f"  Micro-F1:  {info['micro_f1']:.4f}")
        print(f"  Contribution: {info['weighted_contribution']:.4f}")
        report = info["classification_report"]
        for cls, metrics in report.items():
            if isinstance(metrics, dict):
                print(f"  [{cls:25s}] P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1-score']:.3f} support={metrics['support']}")
    print(f"\n{'='*50}")
    print(f"FINAL WEIGHTED SCORE: {results['final_weighted_score']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, help="Ground-truth JSON/JSONL file")
    parser.add_argument("--pred", required=True, help="Prediction JSON/JSONL file")
    args = parser.parse_args()

    def load(path: str) -> list[dict]:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        data = json.loads(text)
        return data if isinstance(data, list) else [data]

    gt = load(args.gt)
    preds = load(args.pred)
    results = evaluate_hybrid(gt, preds)
    print_report(results)


if __name__ == "__main__":
    main()
