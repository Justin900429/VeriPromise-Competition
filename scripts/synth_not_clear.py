"""
Generate synthetic 'Not Clear' evidence_quality samples.

The NC/Clear boundary is subtle — NC evidence EXISTS but is too vague, hedged,
or partial to verify the promise. This script generates three flavors:

  numerical_vague  — specific metrics replaced with qualitative claims
  hedged_future    — action framed as plan/intention rather than completed fact
  partial_metric   — only some required verification data is present

Why this is the highest-leverage augmentation:
  - 124 real NC samples → F1 only 0.36 in ensemble
  - 46% of true NC samples fail to get majority vote (model sees them as Clear)
  - More NC diversity directly attacks this confusion

Usage:
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/synth_not_clear.py \\
        --n 120 --out data/synth/not_clear.jsonl

    # Resume interrupted run
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/synth_not_clear.py \\
        --n 120 --out data/synth/not_clear.jsonl --resume
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import jsonlines

from scripts.local_llm import chat_batch
from src.data.normalize import load_and_normalize

SYSTEM_PROMPT = (
    "你是一位企業永續報告（ESG）標注專家，正在為 NLP 模型生成訓練資料。\n"
    "你的任務是改寫 ESG 報告段落，使其中的「證據」變得不夠清晰、無法充分驗證承諾，"
    "但仍保留某種程度的相關性（不是誤導性的內容，而是模糊或不完整的證據）。\n"
    "生成的文字必須符合真實 ESG 報告的語言風格。"
)

VARIANT_INSTRUCTIONS = {
    "numerical_vague": (
        "請將以下段落改寫，將具體的數字、百分比、目標值等量化指標改為模糊的描述"
        "（如「顯著提升」、「有所改善」、「穩定成長」等），"
        "使證據雖然存在但不夠具體，無法確切驗證承諾是否已達成。\n"
        "保持原文的主題和承諾方向不變，只是讓證據數據變得不清晰。"
    ),
    "hedged_future": (
        "請將以下段落改寫，將已完成或正在進行的行動改為計劃中、努力推動中的狀態"
        "（如將「已完成」改為「計劃完成」、「持續推動」改為「積極評估」），"
        "使段落看似有承諾和意圖，但證據顯示尚未落實，不能確認承諾已兌現。\n"
        "保持 ESG 報告的語言風格和主題。"
    ),
    "partial_metric": (
        "請將以下段落改寫，使其只呈現部分相關指標或僅涵蓋承諾的一部分範疇，"
        "省略關鍵的驗證數據（如只報告一個部門的數據而非全公司、只提前段目標而非完整結果），"
        "讓讀者無法判斷整體承諾是否已充分達成。\n"
        "保持段落流暢，語言風格符合 ESG 報告。"
    ),
}


def build_user_msg(sample: dict, variant: str) -> str:
    instruction = VARIANT_INSTRUCTIONS[variant]
    return (
        f"{instruction}\n\n"
        f"原始段落：\n{sample['data']}\n\n"
        f"承諾句：{sample.get('promise_string') or '（無標注）'}\n"
        f"原始證據句：{sample.get('evidence_string') or '（無標注）'}\n\n"
        "請只輸出改寫後的完整段落，不要加任何說明或前綴："
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=120, help="Target number of synthetic samples")
    parser.add_argument("--out", default="data/synth/not_clear.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", default="data/processed/train.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)

    samples = load_and_normalize(args.data)
    # Source: Clear-labeled samples (rewrite their evidence to be vague/hedged/partial)
    # These have all fields present, giving the LLM the most context
    clear_samples = [
        s for s in samples
        if s["promise_status"] == "Yes"
        and s["evidence_status"] == "Yes"
        and s["evidence_quality"] == "Clear"
    ]
    print(f"Found {len(clear_samples)} Clear source samples to rewrite.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    existing = 0
    if args.resume and Path(args.out).exists():
        with jsonlines.open(args.out) as r:
            existing = sum(1 for _ in r)
        print(f"Resuming: {existing} samples already exist, need {max(0, args.n - existing)} more.")
        if existing >= args.n:
            print("Target already reached.")
            return

    needed = args.n - existing
    variants = ["numerical_vague", "hedged_future", "partial_metric"]
    per_variant = needed // len(variants)
    remainder = needed % len(variants)
    counts = [per_variant + (1 if i < remainder else 0) for i in range(len(variants))]

    print(f"Generating {needed} samples: "
          + ", ".join(f"{v}={c}" for v, c in zip(variants, counts)))

    generated = existing
    with jsonlines.open(args.out, mode="a" if args.resume else "w") as writer:
        for variant, count in zip(variants, counts):
            if count == 0:
                continue

            # Sample `count` source examples (with replacement if needed)
            sources = random.choices(clear_samples, k=count)
            conversations = [(SYSTEM_PROMPT, build_user_msg(s, variant)) for s in sources]

            print(f"\n--- Generating {count} '{variant}' samples ---")
            for batch_start in range(0, len(conversations), args.batch_size):
                batch = conversations[batch_start:batch_start + args.batch_size]
                src_batch = sources[batch_start:batch_start + args.batch_size]
                outputs = chat_batch(
                    batch,
                    model_name=args.model,
                    max_tokens=800,
                    temperature=0.8,
                    tensor_parallel_size=args.tp,
                )
                for src, text in zip(src_batch, outputs):
                    text = text.strip()
                    if len(text) < 30:
                        print(f"  [SKIP] Too short: {text[:60]!r}", file=sys.stderr)
                        continue
                    writer.write({
                        "data": text,
                        "promise_status": src["promise_status"],
                        "verification_timeline": src["verification_timeline"],
                        "evidence_status": "Yes",  # evidence exists, just not clear
                        "evidence_quality": "Not Clear",
                        "synth": True,
                        "synth_variant": variant,
                        "source_id": src.get("id", ""),
                    })
                    generated += 1
                    print(f"  [{generated}/{args.n}] {variant}: {text[:80]}…")

    print(f"\nDone. Generated {generated} total NC samples → {args.out}")


if __name__ == "__main__":
    main()
