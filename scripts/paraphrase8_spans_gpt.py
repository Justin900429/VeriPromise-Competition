"""Paraphrase augmentation WITH spans: rewrite each train paragraph 8 ways AND output each rewrite's
promise_string/evidence_string as VERBATIM substrings of that rewrite (so attention-supervision applies).
Preserves all label-relevant facts. Saves data/synth/paraphrase8_spans.jsonl.
Usage: uv run python scripts/paraphrase8_spans_gpt.py [--model gpt-5.4] [--n 8] [--limit N]"""
from __future__ import annotations
import argparse, asyncio, json, os, re, sys
sys.path.insert(0, ".")
if not os.environ.get("OPENAI_API_KEY") and os.path.exists(".env"):
    for line in open(".env"):
        if line.strip().startswith("OPENAI_API_KEY") and "=" in line:
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
from openai import AsyncOpenAI
FIELDS=["promise_status","verification_timeline","evidence_status","evidence_quality"]

def SYS(n): return f"""你是 ESG 永續報告文字改寫專家。給定「原段落」、其「承諾句(promise)」與「佐證句(evidence)」。
請產生 {n} 種不同表達方式的改寫。對每一個改寫，輸出三項：
1. data：改寫後的完整段落。
2. promise：改寫後段落中對應原承諾句的片段，必須是 data 的「逐字子字串」（一字不差，可直接在 data 中找到）。若原 promise 為空則填空字串。
3. evidence：改寫後段落中對應原佐證句的片段，必須是 data 的「逐字子字串」。若原 evidence 為空則填空字串。

嚴格規則（保留標註正確性）：
- 保留是否含承諾、完成時程語意、佐證的具體程度；不可新增或刪除任何數據、年份、百分比、認證、成果；不可把模糊變具體或具體變模糊。
- 只改變遣詞、句構、語序；{n} 種改寫彼此不同。
- promise / evidence 必須是該 data 的精確子字串（用於標註對齊），請從 data 中原樣複製。

只輸出 JSON：{{"rewrites":[{{"data":"...","promise":"...","evidence":"..."}}, ... 共 {n} 個]}}"""

def parse(t, n):
    for g in reversed(re.findall(r"\{.*\}", t or "", re.S)):
        try:
            rw=json.loads(g).get("rewrites")
            if isinstance(rw,list): return rw[:n]
        except Exception: pass
    return []

async def one(c, model, row, n, sem):
    async with sem:
        msg=f"原段落：{row['data']}\n承諾句：{row.get('promise_string','') or ''}\n佐證句：{row.get('evidence_string','') or ''}"
        for a in range(5):
            try:
                r=await c.chat.completions.create(model=model,
                    messages=[{"role":"system","content":SYS(n)},{"role":"user","content":msg}],
                    max_completion_tokens=9000)
                return row, parse(r.choices[0].message.content, n)
            except Exception as e:
                if a==4: print(f"FAIL {row['id']}: {e}"); return row, []
                await asyncio.sleep(2**a)

async def main_async(model, n, limit):
    tr=[json.loads(l) for l in open("data/processed/train.jsonl") if l.strip()]
    if limit: tr=tr[:limit]
    print(f"model={model}  paraphrasing+spans {len(tr)} rows x{n}", flush=True)
    c=AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"]); sem=asyncio.Semaphore(8)
    res=await asyncio.gather(*[one(c,model,row,n,sem) for row in tr])
    out=[]; span_ok=0; span_tot=0
    for row, rewrites in res:
        for k,rw in enumerate(rewrites):
            if not isinstance(rw,dict) or not rw.get("data"): continue
            d=str(rw["data"]).strip()
            # keep span only if it's a real substring of the rewrite (else empty -> attn-sup skips that head)
            ps=str(rw.get("promise","") or "").strip(); ev=str(rw.get("evidence","") or "").strip()
            ps=ps if (ps and ps in d) else ""
            ev=ev if (ev and ev in d) else ""
            if (row.get("promise_string") or "").strip(): span_tot+=1; span_ok+= (ps!="")
            out.append({"id":f"paraS_{row['id']}_{k}","data":d,"esg_type":row.get("esg_type",""),
                        "company":row.get("company",""),"promise_string":ps,"evidence_string":ev,
                        **{f:row.get(f) for f in FIELDS}})
    import jsonlines
    with jsonlines.open("data/synth/paraphrase8_spans.jsonl","w") as w: w.write_all(out)
    has_span=sum(1 for r in out if (r["promise_string"] or r["evidence_string"]))
    print(f"wrote {len(out)} paraphrases -> data/synth/paraphrase8_spans.jsonl")
    print(f"  rows with valid attn-sup span: {has_span}/{len(out)} ({100*has_span/max(1,len(out)):.0f}%)")
    print(f"  promise-span recovered (where orig had one): {span_ok}/{span_tot} ({100*span_ok/max(1,span_tot):.0f}%)")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--model",default="gpt-5.4"); ap.add_argument("--n",type=int,default=8); ap.add_argument("--limit",type=int,default=0)
    a=ap.parse_args(); asyncio.run(main_async(a.model,a.n,a.limit))
