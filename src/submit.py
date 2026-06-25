"""Validate and write final prediction JSON for submission."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data.normalize import (
    VALID_EVIDENCE_QUALITY,
    VALID_EVIDENCE_STATUS,
    VALID_PROMISE_STATUS,
    VALID_VERIFICATION_TIMELINE,
    validate_sample,
)

REQUIRED_FIELDS = ("id", "data", "promise_status", "verification_timeline", "evidence_status", "evidence_quality")


def validate_submission(preds: list[dict], strict: bool = True) -> list[str]:
    errors: list[str] = []
    for i, p in enumerate(preds):
        sid = p.get("id", f"[{i}]")
        for f in REQUIRED_FIELDS:
            if f not in p:
                errors.append(f"Sample {sid}: missing field '{f}'")
        field_errors = validate_sample(p)
        for e in field_errors:
            errors.append(f"Sample {sid}: {e}")
        # Ensure no empty strings in label fields
        for f in ("promise_status", "verification_timeline", "evidence_status", "evidence_quality"):
            if p.get(f) == "":
                errors.append(f"Sample {sid}: field '{f}' is empty string — use 'N/A'")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--schema", choices=["strict", "warn"], default="strict")
    args = parser.parse_args()

    preds = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    if not isinstance(preds, list):
        preds = [preds]

    errors = validate_submission(preds, strict=(args.schema == "strict"))
    if errors:
        for e in errors:
            print(f"[ERROR] {e}", file=sys.stderr)
        if args.schema == "strict":
            sys.exit(1)
    else:
        print(f"Validation passed: {len(preds)} predictions look correct.")
        print("Ready for submission.")


if __name__ == "__main__":
    main()
