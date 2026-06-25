"""Extract raw VT facts (incl. explicit target_year) with Qwen on ensemble promise=Yes rows.
Saves id -> raw facts dict -> runs/vt_facts_qwen.json (for explicit-year targeted override)."""
from __future__ import annotations
import json, re, sys
sys.path.insert(0, ".")
from collections import Counter

MODEL="Qwen/Qwen3.6-27B-FP8"
ENC=["encoder_attn_v3","encoder_attn_v3_s456","encoder_attn_v3_s789","encoder_attn_v3_s2345","encoder_attn_v3_s3456","encoder_attn_v3_s4567","encoder_attn_v3_s6789","encoder_fullsynth_s42","encoder_fullsynth_s456","encoder_fullsynth_s789","encoder_fullsynth_s3456","encoder_deberta_s42"]
VT_SYS="""你是 ESG 永續報告分析師。此報告發布於 2024 年。整個任務皆為繁體中文，請以繁體中文思考。
給定含承諾的段落，請「只擷取事實」，不要自己下最終時程結論。特別注意：若文中有明確的目標年份（如 2025、2030、2050、民國114年）請務必填入 target_year。輸出 JSON：
{"has_completed":已完成或已建立常態機制(true/false),"has_future_target":有尚未完成、指向未來的目標(true/false),"target_year":未來目標最終(最晚)的西元年份數字；若無明確年份填null,"horizon":無明確年份時為"within_2"/"2_to_5"/"more_than_5"/"unknown"}
最後一行只輸出上述 JSON。"""

def last_json(t):
    for g in reversed(re.findall(r"\{[^{}]*\}", t or "", re.S)):
        try: return json.loads(g)
        except Exception: pass
    return None

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--split",choices=["val","test"],default="val")
    ap.add_argument("--all",action="store_true",help="run on ALL rows (gate at application) — closes ratio-match gap")
    ap.add_argument("--out",default=None)
    a=ap.parse_args()
    from scripts.local_llm import chat_batch
    if a.split=="test":
        rows=json.load(open("data/raw/vpesg4k_test_2000.json")); probpath="test_probs.json"
    else:
        rows=json.load(open(f"runs/{ENC[0]}/val_probs.json")); probpath="val_probs.json"
    order=[r["id"] for r in rows]; data={r["id"]:r["data"] for r in rows}
    if a.all:
        ids=order
    else:
        probs=[{r["id"]:r["_probs"] for r in json.load(open(f"runs/{e}/{probpath}"))} for e in ENC]
        def psy(sid):
            ct=Counter()
            for p in probs: ct[max(["Yes","No"],key=lambda c:p[sid]["promise_status"].get(c,0.0))]+=1
            return ct.most_common(1)[0][0]=="Yes"
        ids=[sid for sid in order if psy(sid)]
    OUT=a.out or ("runs/vt_facts_qwen.json" if a.split=="val" else "runs/vt_facts_test.json")
    print(f"rows={len(ids)}", flush=True)
    outs=chat_batch([(VT_SYS,f"段落：{data[s]}") for s in ids], model_name=MODEL, max_tokens=256, temperature=0.0, tensor_parallel_size=2, max_model_len=2560)
    facts={s:(last_json(o) or {}) for s,o in zip(ids,outs)}
    json.dump(facts, open(OUT,"w"), ensure_ascii=False)
    yrs=[f.get("target_year") for f in facts.values() if isinstance(f.get("target_year"),(int,float))]
    print(f"rows with explicit year: {len(yrs)}; saved {OUT}")

if __name__=="__main__":
    main()
