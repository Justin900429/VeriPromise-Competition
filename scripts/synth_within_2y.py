"""
Augment within_2_years samples via paraphrase (date perturbation + LLM back-translation).

Usage:
    uv run python scripts/synth_within_2y.py --n 50 --out data/synth/within_2y.jsonl
    uv run python scripts/synth_within_2y.py --n 50 --no-backtranslate --out data/synth/within_2y.jsonl
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import jsonlines

from src.data.augment import perturb_timeline_text
from src.data.normalize import load_and_normalize


def _is_chinese(text: str, threshold: float = 0.3) -> bool:
    """Return True if at least `threshold` of characters are CJK."""
    if not text:
        return False
    cjk = sum(1 for c in text if '一' <= c <= '鿿')
    return cjk / len(text) >= threshold

BACKTRANSLATE_SYSTEM = (
    "你是一位繁體中文翻譯專家。"
    "我會給你一段繁體中文，請你用不同的字詞和句型將其改寫成另一段自然的繁體中文，"
    "保留原意和時程含義，但改變表達方式，使語句更多樣化。"
    "請直接輸出改寫後的繁體中文段落，不要輸出任何英文，不要加任何說明。"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--out", default="data/synth/within_2y.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", default="data/processed/train.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size (number of GPUs)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-backtranslate", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Append to existing file to reach --n total")
    args = parser.parse_args()

    random.seed(args.seed)

    samples = load_and_normalize(args.data)
    w2y = [s for s in samples if s["verification_timeline"] == "within_2_years"]
    print(f"Found {len(w2y)} within_2_years source samples.")

    if not w2y:
        print("[ERROR] No within_2_years samples. Run normalize first.", file=sys.stderr)
        sys.exit(1)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # Count already-generated samples when resuming
    existing = 0
    if args.resume and Path(args.out).exists():
        with jsonlines.open(args.out) as r:
            existing = sum(1 for _ in r)
        print(f"Resuming: {existing} samples already exist, need {max(0, args.n - existing)} more.")
        if existing >= args.n:
            print("Target already reached.")
            return

    generated = existing
    counter = existing

    with jsonlines.open(args.out, mode="a" if args.resume else "w") as writer:
        # Round 1: regex date perturbation (free, no model needed)
        for source in w2y:
            for variant_text in perturb_timeline_text(source["data"]):
                if generated >= args.n:
                    break
                synth = dict(source)
                synth["id"] = f"synth_w2y_perturb_{counter:04d}"
                synth["data"] = variant_text
                synth["synth"] = True
                synth["synth_type"] = "perturbation"
                writer.write(synth)
                generated += 1
                counter += 1
            if generated >= args.n:
                break

        print(f"Perturbation pass: {generated} samples.")

        # Round 2: LLM back-translation
        if generated < args.n and not args.no_backtranslate:
            from scripts.local_llm import chat_batch

            remaining = args.n - generated
            pool = (w2y * ((remaining // len(w2y)) + 2))[:remaining]
            random.shuffle(pool)

            for batch_start in range(0, len(pool), args.batch_size):
                if generated >= args.n:
                    break
                batch = pool[batch_start : batch_start + args.batch_size]
                conversations = [(BACKTRANSLATE_SYSTEM, s["data"]) for s in batch]
                responses = chat_batch(conversations, model_name=args.model, max_tokens=512, temperature=0.6, tensor_parallel_size=args.tp)

                for source, bt in zip(batch, responses):
                    if not bt or bt == source["data"] or not _is_chinese(bt):
                        continue
                    synth = dict(source)
                    synth["id"] = f"synth_w2y_bt_{counter:04d}"
                    synth["data"] = bt
                    synth["synth"] = True
                    synth["synth_type"] = "backtranslation"
                    writer.write(synth)
                    generated += 1
                    counter += 1
                    if generated >= args.n:
                        break

                print(f"  Backtranslation batch: {generated} total so far")

    print(f"Generated {generated} within_2_years synth samples → {args.out}")


if __name__ == "__main__":
    main()
