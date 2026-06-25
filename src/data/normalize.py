"""Label normalization and validation at I/O boundaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

LABEL_ALIASES: dict[str, str] = {
    "longer_than_5_years": "more_than_5_years",
    "": "N/A",
}

VALID_PROMISE_STATUS = {"Yes", "No"}
VALID_VERIFICATION_TIMELINE = {
    "already", "within_2_years", "between_2_and_5_years", "more_than_5_years", "N/A"
}
VALID_EVIDENCE_STATUS = {"Yes", "No", "N/A"}
VALID_EVIDENCE_QUALITY = {"Clear", "Not Clear", "Misleading", "N/A"}

CONDITIONAL_FIELDS = ("verification_timeline", "evidence_status", "evidence_quality")


def normalize_label(field: str, value: str) -> str:
    v = LABEL_ALIASES.get(value, value)
    # promise_status must never be N/A
    if field == "promise_status" and v == "N/A":
        raise ValueError(f"promise_status cannot be N/A (raw='{value}')")
    return v


def normalize_sample(sample: dict) -> dict:
    out = dict(sample)
    out["promise_status"] = normalize_label("promise_status", sample.get("promise_status", ""))
    for f in CONDITIONAL_FIELDS:
        out[f] = normalize_label(f, sample.get(f, ""))

    # Enforce hierarchical constraints on labels
    if out["promise_status"] == "No":
        out["verification_timeline"] = "N/A"
        out["evidence_status"] = "N/A"
        out["evidence_quality"] = "N/A"
    elif out["evidence_status"] == "No":
        out["evidence_quality"] = "N/A"

    # Normalize ESG type: split, dedup, sort
    esg = out.get("esg_type", "")
    if esg:
        parts = sorted(set(p.strip() for p in esg.split(";") if p.strip()))
        out["esg_type"] = ";".join(parts)

    return out


def validate_sample(sample: dict) -> list[str]:
    errors: list[str] = []
    ps = sample.get("promise_status", "")
    vt = sample.get("verification_timeline", "")
    es = sample.get("evidence_status", "")
    eq = sample.get("evidence_quality", "")

    if ps not in VALID_PROMISE_STATUS:
        errors.append(f"promise_status '{ps}' not in {VALID_PROMISE_STATUS}")
    if vt not in VALID_VERIFICATION_TIMELINE:
        errors.append(f"verification_timeline '{vt}' not in valid set")
    if es not in VALID_EVIDENCE_STATUS:
        errors.append(f"evidence_status '{es}' not in valid set")
    if eq not in VALID_EVIDENCE_QUALITY:
        errors.append(f"evidence_quality '{eq}' not in valid set")

    if ps == "No":
        if vt != "N/A" or es != "N/A" or eq != "N/A":
            errors.append("promise_status=No but conditional fields are not N/A")
    if es == "No" and eq != "N/A":
        errors.append("evidence_status=No but evidence_quality is not N/A")

    return errors


def load_and_normalize(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".jsonl":
        import jsonlines
        with jsonlines.open(path) as reader:
            raw = list(reader)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raw = [raw]
    results = []
    for i, s in enumerate(raw):
        norm = normalize_sample(s)
        errs = validate_sample(norm)
        if errs:
            print(f"[WARN] sample {s.get('id', i)}: {errs}", file=sys.stderr)
        results.append(norm)
    return results


def main() -> None:
    import argparse
    import jsonlines

    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    samples = load_and_normalize(args.input)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(args.out, mode="w") as writer:
        writer.write_all(samples)
    print(f"Wrote {len(samples)} normalized samples → {args.out}")


if __name__ == "__main__":
    main()
