"""Assemble a per-field ensemble submission from a pool of attn-sup encoders.

This unifies the two ensembles whose hierarchy-gated combine is the final submission:

  --pool orig  (postproc=minimal) -> reproduces ensemble "B" (public LB 0.624)
  --pool ss    (postproc=full)    -> reproduces ensemble "A" (public LB 0.627)
  --pool combo (postproc=full)    -> the best single held-out ensemble (val 0.6607)

Pipeline (per field, independent):
  1. plurality vote over the encoder pool (tie-break by averaged softmax prob)
  2. per-company PROMISE_STATUS ratio-match (train+val prior; PS only)
  3. [full only] keyword PS overrides  (commitment-cue -> Yes; boilerplate / no-cue -> No)
  4. VT explicit-year override; [full only] VT "strategy-E" (RE100/net-zero -> long-term,
     protect 'already', else a no-year future commitment -> between_2_and_5_years)
  5. micro-variant B hierarchy: a downstream N/A on a positive-parent row is provably wrong
     (the 4 fields are a biconditional hierarchy with 0 exceptions on 2000 labeled rows),
     so replace it with the field's own best *real* class (argmax of averaged non-N/A prob)
  6. [full only] keyword ES/EQ overrides (quantified metric -> ES=Yes; ISO/3rd-party -> EQ=Clear)

Inputs (produced earlier in the pipeline; see README):
  runs/<enc>/test_probs.json   per-encoder softmax probs        (scripts/infer_encoder.py)
  runs/vt_facts_test.json       LLM-extracted VT facts           (scripts/vt_facts_qwen.py)
  data/processed/train.jsonl, data/raw/vpesg4k_val_1000.json    for the PS prior

Usage:
  uv run python scripts/build_submission.py --pool ss   --out runs/ensemble_A
  uv run python scripts/build_submission.py --pool orig --out runs/ensemble_B
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from src.data.normalize import load_and_normalize

FIELDS = ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]
COND = FIELDS[1:]
CL = {
    "promise_status": ["Yes", "No"],
    "verification_timeline": ["already", "within_2_years", "between_2_and_5_years",
                              "more_than_5_years", "N/A"],
    "evidence_status": ["Yes", "No", "N/A"],
    "evidence_quality": ["Clear", "Not Clear", "Misleading", "N/A"],
}
REAL = {f: [c for c in CL[f] if c != "N/A"] for f in FIELDS}

# ---- the three named encoder pools (run-dir names under runs/) -------------------------
POOLS = {
    # 11 original attn-sup prepare encoders (train+val + within_2y/misleading synth). LB 0.624.
    "orig": [
        "prep_abl_attnsup_s123", "prep_abl_attnsup_s456", "prep_abl_attnsup_s789",
        "prep_attnsup_v3_s2345", "prep_attnsup_v3_s3456", "prep_attnsup_v3_s4567", "prep_attnsup_v3_s6789",
        "prep_attnsup_fs_s42", "prep_attnsup_fs_s456", "prep_attnsup_fs_s789", "prep_attnsup_fs_s3456",
    ],
    # 15 semi-supervised encoders (train+val + within_2y + pseudo-test). LB 0.627.
    "ss": [
        "prep_ss_abl_attnsup_s123", "prep_ss_abl_attnsup_s456", "prep_ss_abl_attnsup_s789",
        "prep_ss_attnsup_v3_s2345", "prep_ss_attnsup_v3_s3456", "prep_ss_attnsup_v3_s4567",
        "prep_ss_attnsup_v3_s6789", "prep_ss_attnsup_v3_s111", "prep_ss_attnsup_v3_s222",
        "prep_ss_attnsup_fs_s42", "prep_ss_attnsup_fs_s456", "prep_ss_attnsup_fs_s789",
        "prep_ss_attnsup_fs_s3456", "prep_ss_attnsup_fs_s111", "prep_ss_attnsup_fs_s222",
    ],
}
# combo = ss (pseudo) + aS (paraphrase-with-spans). Best single held-out ensemble (val 0.6607).
POOLS["combo"] = POOLS["ss"] + [e.replace("prep_ss_", "prep_aS_") for e in POOLS["ss"]]

# ---- keyword rules (full postproc only); precision figures measured on held-out val ----
RE100 = re.compile(r"RE\s*100|net[\s\-]?zero", re.I)                 # -> more_than_5_years
ISO_CLEAR = re.compile(r"ISO\s*\d|(第三方|外部).{0,4}(查證|驗證|確信)|舉辦|辦理", re.I)  # ES=Yes -> Clear
ZHI = re.compile(r"致力|將持續|逐步")                                  # commitment language -> PS Yes
NO_KW = re.compile(r"永續性報導準則|GSSB")                            # reporting boilerplate -> PS No
YES_CUE = re.compile(  # total ABSENCE of any commitment cue -> PS No
    r"(致力|承諾|將|未來|持續|推動|目標|期許|逐步|邁向|規劃|預計|確保|落實|強化|提升|改善|促進|打造|建立|建置|導入|訂定|制定|制訂|設定|"
    r"要求|鼓勵|支持|杜絕|減少|降低|增加|減量|淨零|RE\s*100|SBTi|定期|每年|每季|每半年|不斷|提供|設有|訂有|遵循|恪遵|維持|防止|"
    r"為了|為使|為協助|為維持|為構建|為響應|為能|藉由|透過|長期耕耘|啟動|展開|投入|積極|成立|負責|規畫|監控|管理作業|取得|入選|榮獲|首度|共同投入)",
    re.I)
UNIT_ES = re.compile(r"\d+\s*(MWh|MW|kWh|tCO2e|kgCO2e|噸|公噸|人次|人|件|場|家|次|項)", re.I)  # -> ES=Yes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=list(POOLS), default="ss")
    ap.add_argument("--encoders", nargs="*", help="override the pool with an explicit list of run names")
    ap.add_argument("--postproc", choices=["minimal", "full", "auto"], default="auto",
                    help="minimal=orig/0.624 recipe, full=ss/0.627 recipe, auto=full unless pool==orig")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", required=True, help="output dir (writes test_predictions.{json,csv})")
    ap.add_argument("--mislead-flags", default="runs/misleading_test_flagged.json",
                    help="optional JSON list of ids to force EQ=Misleading (the disabled 'trick'; "
                         "absent by default -> no Misleading flags)")
    a = ap.parse_args()

    ENC = a.encoders or POOLS[a.pool]
    full = (a.postproc == "full") or (a.postproc == "auto" and a.pool != "orig")
    R = a.runs_dir

    base = json.load(open(f"{R}/{ENC[0]}/test_probs.json"))
    order = [r["id"] for r in base]
    comp = {r["id"]: r.get("company", "?") for r in base}
    dat = {r["id"]: r.get("data", "") for r in base}
    probs = [{r["id"]: r["_probs"] for r in json.load(open(f"{R}/{e}/test_probs.json"))} for e in ENC]
    facts = json.load(open(f"{R}/vt_facts_test.json"))
    mislead = (set(json.load(open(a.mislead_flags)))
               if full and os.path.exists(a.mislead_flags) else set())

    def AV(sid, f):  # averaged softmax prob per class
        acc = {c: 0.0 for c in CL[f]}
        for p in probs:
            for c in acc:
                acc[c] += p[sid][f].get(c, 0.0)
        return {c: acc[c] / len(probs) for c in acc}

    A = {sid: {f: AV(sid, f) for f in FIELDS} for sid in order}

    def vote(sid, f):  # plurality, tie-break by averaged prob
        ct = Counter()
        for p in probs:
            ct[max(CL[f], key=lambda c: p[sid][f].get(c, 0.0))] += 1
        return max(CL[f], key=lambda c: (ct[c], A[sid][f][c]))

    # per-company PS prior from train+val (legitimate: hidden test is separate)
    rate = defaultdict(lambda: [0, 0])
    for x in (json.loads(l) for l in open("data/processed/train.jsonl") if l.strip()):
        rate[x["company"]][0] += x["promise_status"] == "Yes"
        rate[x["company"]][1] += 1
    for x in load_and_normalize("data/raw/vpesg4k_val_1000.json"):
        rate[x["company"]][0] += x["promise_status"] == "Yes"
        rate[x["company"]][1] += 1
    rate = {c: (y / n if n else 0.6) for c, (y, n) in rate.items()}

    def year_bucket(s):
        y = facts.get(s, {}).get("target_year")
        if isinstance(y, (int, float)) and 2000 <= y <= 2100:
            return ("within_2_years" if y <= 2026 else
                    "between_2_and_5_years" if y <= 2029 else "more_than_5_years")
        return None

    def has_completed(s):  # LLM says done & not a future target -> protect 'already'
        f = facts.get(s, {})
        return bool(f.get("has_completed")) and not bool(f.get("has_future_target"))

    pred = [{"id": s, **{f: vote(s, f) for f in FIELDS}} for s in order]

    # (2) per-company PS ratio-match (largest-remainder quota by Yes-confidence)
    by = defaultdict(list)
    for i, r in enumerate(pred):
        by[comp[r["id"]]].append(i)
    for c, idxs in by.items():
        if c not in rate:
            continue
        t = round(rate[c] * len(idxs))
        ranked = sorted(idxs, key=lambda i: A[order[i]]["promise_status"]["Yes"], reverse=True)
        for rk, i in enumerate(ranked):
            pred[i]["promise_status"] = "Yes" if rk < t else "No"

    # (3) keyword PS overrides (full only)
    if full:
        for r in pred:
            d = dat.get(r["id"], "")
            if r["promise_status"] == "No" and ZHI.search(d):
                r["promise_status"] = "Yes"
            if r["promise_status"] == "Yes" and NO_KW.search(d):
                r["promise_status"] = "No"
            if r["promise_status"] == "Yes" and not YES_CUE.search(d):
                r["promise_status"] = "No"

    # (4) VT override
    for r in pred:
        if r["promise_status"] != "Yes":
            continue
        s = r["id"]
        if full and RE100.search(dat.get(s, "")):
            r["verification_timeline"] = "more_than_5_years"
            continue
        yb = year_bucket(s)
        if yb:
            r["verification_timeline"] = yb
        elif full:  # strategy-E: protect 'already', else default future-no-year -> between
            if r["verification_timeline"] == "already" or has_completed(s):
                pass
            else:
                r["verification_timeline"] = "between_2_and_5_years"

    # (5) micro-variant B hierarchy + (6) keyword ES/EQ overrides (full only)
    def hier(r):
        s = r["id"]
        if r["promise_status"] == "No":
            for k in COND:
                r[k] = "N/A"
            return r
        if r["verification_timeline"] == "N/A":
            r["verification_timeline"] = max(REAL["verification_timeline"], key=lambda c: A[s]["verification_timeline"][c])
        if r["evidence_status"] == "N/A":
            r["evidence_status"] = max(REAL["evidence_status"], key=lambda c: A[s]["evidence_status"][c])
        if full and r["evidence_status"] != "Yes" and UNIT_ES.search(dat.get(s, "")):
            r["evidence_status"] = "Yes"
        if r["evidence_status"] == "No":
            r["evidence_quality"] = "N/A"
        elif r["evidence_quality"] == "N/A":
            r["evidence_quality"] = max(REAL["evidence_quality"], key=lambda c: A[s]["evidence_quality"][c])
        if full and r["evidence_status"] == "Yes" and ISO_CLEAR.search(dat.get(s, "")):
            r["evidence_quality"] = "Clear"
        if r["evidence_status"] == "Yes" and s in mislead:
            r["evidence_quality"] = "Misleading"
        return r

    pred = [hier(r) for r in pred]

    out = []
    for i, r in enumerate(pred):
        row = dict(base[i])
        row.pop("_probs", None)
        row.update({f: r[f] for f in FIELDS})
        out.append(row)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(f"{a.out}/test_predictions.json", "w"), ensure_ascii=False, indent=2)
    with open(f"{a.out}/test_predictions.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["id"] + FIELDS)
        w.writeheader()
        for r in out:
            w.writerow({k: r[k] for k in ["id"] + FIELDS})
    print(f"wrote {a.out}/test_predictions.{{json,csv}}  pool={a.pool} postproc={'full' if full else 'minimal'} "
          f"encoders={len(ENC)} mislead_flags={len(mislead)}")
    print("dist:", {f: dict(Counter(r[f] for r in out)) for f in FIELDS})


if __name__ == "__main__":
    main()
