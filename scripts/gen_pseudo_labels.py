"""Generate semi-supervised pseudo-labels on the unlabeled test set.

Stage A of the semi-supervised recipe: a *train-only* (held-out-val) encoder ensemble
predicts the 2000 test paragraphs; rows it is confident on become extra training data for
the Stage-C "ss"/"combo" encoders. Confidence = the MINIMUM, over the fields that are
active for that row (per the label hierarchy), of the field's max averaged-softmax prob.
Keep rows with confidence >= threshold (0.8 -> ~746 rows), hierarchy-enforced.

Inputs:  runs/<enc>/test_probs.json for each held-out (non-prepare) encoder
         (produced by scripts/infer_encoder.py on data/raw/vpesg4k_test_2000.json)
Output:  data/synth/pseudo_test_c80.jsonl  (rows carry synth=true and the source `data`)

Usage:
  uv run python scripts/gen_pseudo_labels.py --conf 0.8 \
      --encoders attnsup_v3_s2345 attnsup_v3_s3456 ... \
      --out data/synth/pseudo_test_c80.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]
CL = {
    "promise_status": ["Yes", "No"],
    "verification_timeline": ["already", "within_2_years", "between_2_and_5_years",
                              "more_than_5_years", "N/A"],
    "evidence_status": ["Yes", "No", "N/A"],
    "evidence_quality": ["Clear", "Not Clear", "Misleading", "N/A"],
}

# default held-out ensemble = the 11 original attn-sup encoders (train-only, no pseudo)
DEFAULT_ENC = [
    "abl_attnsup_s123", "abl_attnsup_s456", "abl_attnsup_s789",
    "attnsup_v3_s2345", "attnsup_v3_s3456", "attnsup_v3_s4567", "attnsup_v3_s6789",
    "attnsup_fs_s42", "attnsup_fs_s456", "attnsup_fs_s789", "attnsup_fs_s3456",
]


def enforce(p):
    if p["promise_status"] == "No":
        p["verification_timeline"] = p["evidence_status"] = p["evidence_quality"] = "N/A"
    elif p["evidence_status"] == "No":
        p["evidence_quality"] = "N/A"
    return p


def active_fields(p):
    """Fields whose prediction is a *real* (non-N/A) class given the hierarchy."""
    out = ["promise_status"]
    if p["promise_status"] == "Yes":
        out += ["verification_timeline", "evidence_status"]
        if p["evidence_status"] == "Yes":
            out.append("evidence_quality")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="*", default=DEFAULT_ENC)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--conf", type=float, default=0.8)
    ap.add_argument("--out", default="data/synth/pseudo_test_c80.jsonl")
    a = ap.parse_args()

    base = json.load(open(f"{a.runs_dir}/{a.encoders[0]}/test_probs.json"))
    order = [r["id"] for r in base]
    meta = {r["id"]: r for r in base}
    probs = [{r["id"]: r["_probs"] for r in json.load(open(f"{a.runs_dir}/{e}/test_probs.json"))}
             for e in a.encoders]

    def avg(sid, f):
        acc = {c: 0.0 for c in CL[f]}
        for p in probs:
            for c in acc:
                acc[c] += p[sid][f].get(c, 0.0)
        return {c: acc[c] / len(probs) for c in acc}

    kept = []
    for sid in order:
        A = {f: avg(sid, f) for f in FIELDS}
        pred = enforce({f: max(CL[f], key=lambda c: A[f][c]) for f in FIELDS})
        conf = min(A[f][pred[f]] for f in active_fields(pred))
        if conf >= a.conf:
            row = {k: meta[sid].get(k) for k in ("id", "data", "company", "esg_type") if k in meta[sid]}
            row.update({f: pred[f] for f in FIELDS})
            row["synth"] = True
            kept.append(row)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fp:
        for r in kept:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {a.out}  ({len(kept)}/{len(order)} test rows at conf>={a.conf})")


if __name__ == "__main__":
    main()
