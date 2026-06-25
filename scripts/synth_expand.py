"""
Expand existing synth pools for within_2_years and Misleading by generating
additional paraphrase variants of already-generated samples.

Run this AFTER synth_within_2y.py and synth_misleading.py have already been run.
It takes existing synth samples (+ real samples) and asks the LLM to produce
new paraphrases, adding diversity without needing more source material.

Usage:
    # Expand within_2y from ~61 → 100
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/synth_expand.py \\
        --class within_2_years --target 100 --out data/synth/within_2y.jsonl

    # Expand Misleading from ~41 → 80
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/synth_expand.py \\
        --class misleading --target 80 --out data/synth/misleading.jsonl
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import jsonlines

from scripts.local_llm import chat_batch
from src.data.normalize import load_and_normalize

SYSTEM_PARAPHRASE = (
    "你是一位繁體中文改寫專家，專門為 NLP 訓練資料生成多樣化的段落變體。\n"
    "請用不同的字詞、句型和表達方式改寫給定的 ESG 報告段落，保留原意、主題與標注含義，"
    "但讓文字看起來像是來自不同公司或不同年份的報告。\n"
    "改寫後的段落必須符合真實 ESG 報告的書面語言風格。"
)

SYSTEM_MISLEADING_EXPAND = (
    "你是一位資料標注專家，專門為 NLP 模型生成對抗樣本。\n"
    "我會給你一段已被標注為「Misleading 誤導性證據」的 ESG 報告段落，"
    "請用不同的表達方式改寫，保留其中『承諾存在但證據無法支持或與承諾矛盾』的性質，"
    "使其看起來像是來自不同公司的報告。\n"
    "輸出格式：直接輸出改寫後的段落，不要加說明。"
)


def load_synth_file(path: str) -> list[dict]:
    samples = []
    with jsonlines.open(path) as r:
        for s in r:
            samples.append(s)
    return samples


def build_paraphrase_msg(sample: dict) -> str:
    return (
        f"請改寫以下段落，保留其標注含義但使用不同的表達方式：\n\n"
        f"{sample['data']}\n\n"
        "請直接輸出改寫後的段落："
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--class", dest="cls", required=True,
                        choices=["within_2_years", "misleading"])
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", default="data/processed/train.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    random.seed(args.seed)
    out_path = Path(args.out)

    # Count existing samples in output file
    existing_samples = []
    if out_path.exists():
        existing_samples = load_synth_file(str(out_path))
    existing_count = len(existing_samples)
    print(f"Existing samples in {out_path}: {existing_count}, target: {args.target}")

    if existing_count >= args.target:
        print("Target already reached.")
        return

    needed = args.target - existing_count
    print(f"Need to generate {needed} more samples.")

    # Source pool: existing synth + real training samples with this label
    real_samples = load_and_normalize(args.data)
    if args.cls == "within_2_years":
        real_for_class = [s for s in real_samples
                          if s["verification_timeline"] == "within_2_years"]
        system_prompt = SYSTEM_PARAPHRASE
        label_fields = lambda src: {
            "promise_status": src["promise_status"],
            "verification_timeline": "within_2_years",
            "evidence_status": src["evidence_status"],
            "evidence_quality": src["evidence_quality"],
        }
    else:  # misleading
        real_for_class = [s for s in real_samples
                          if s["evidence_quality"] == "Misleading"]
        system_prompt = SYSTEM_MISLEADING_EXPAND
        label_fields = lambda src: {
            "promise_status": src["promise_status"],
            "verification_timeline": src["verification_timeline"],
            "evidence_status": "Yes",
            "evidence_quality": "Misleading",
        }

    source_pool = real_for_class + existing_samples
    print(f"Source pool: {len(real_for_class)} real + {len(existing_samples)} existing synth "
          f"= {len(source_pool)} total")

    sources = random.choices(source_pool, k=needed)
    conversations = [(system_prompt, build_paraphrase_msg(s)) for s in sources]

    print(f"Generating {needed} samples via LLM paraphrase...")
    generated = existing_count
    with jsonlines.open(out_path, mode="a") as writer:
        for batch_start in range(0, len(conversations), args.batch_size):
            batch_convs = conversations[batch_start:batch_start + args.batch_size]
            batch_srcs  = sources[batch_start:batch_start + args.batch_size]
            outputs = chat_batch(
                batch_convs,
                model_name=args.model,
                max_tokens=800,
                temperature=0.85,
                tensor_parallel_size=args.tp,
            )
            for src, text in zip(batch_srcs, outputs):
                text = text.strip()
                if len(text) < 30:
                    continue
                entry = {"data": text, "synth": True, "source_id": src.get("id", "")}
                entry.update(label_fields(src))
                writer.write(entry)
                generated += 1
                print(f"  [{generated}/{args.target}] {text[:80]}…")

    print(f"\nDone. Total {generated} samples → {out_path}")


if __name__ == "__main__":
    main()
