"""
Run inference with the trained HierarchicalESGClassifier on a test file.

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/infer_encoder.py \
        --model  runs/encoder_cv \
        --data   data/raw/vpesg4k_test_2000.json \
        --out    runs/encoder_cv/test_predictions.json

    # With labeled val file (also prints metrics):
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/infer_encoder.py \
        --model  runs/encoder_cv \
        --data   data/raw/vpesg4k_val_1000.json \
        --out    runs/encoder_cv/val_predictions.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.normalize import load_and_normalize
from src.eval import evaluate_hybrid
from src.infer.consistency import enforce_hierarchy
from src.train.label_schema import FIELDS, IDX_TO_LABEL
from src.train.train_encoder import ESGCollator, ESGEncoderDataset, HierarchicalESGClassifier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  required=True, help="Dir with best_model.pt + tokenizer/")
    parser.add_argument("--data",   required=True, help="JSON file to predict on")
    parser.add_argument("--out",    required=True, help="Output JSON path")
    parser.add_argument("--batch",  type=int, default=64)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--encoder-name", default="hfl/chinese-roberta-wwm-ext-large")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model)

    # Load samples (try labeled format first, fall back to raw JSON)
    try:
        samples = load_and_normalize(args.data)
        has_labels = bool(samples and samples[0].get("promise_status"))
    except Exception:
        with open(args.data) as f:
            raw = json.load(f)
        samples = raw if isinstance(raw, list) else list(raw.values())
        has_labels = False

    print(f"Loaded {len(samples)} samples  |  labels={'yes' if has_labels else 'no'}")

    # Load tokenizer and model
    tok_dir = model_dir / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(tok_dir if tok_dir.exists() else args.encoder_name)

    cfg_path = model_dir / "model_config.json"
    if cfg_path.exists():
        model_cfg = json.loads(cfg_path.read_text())
    else:
        model_cfg = {"encoder_name": args.encoder_name}
    prepend_company = model_cfg.pop("prepend_company", False)
    model = HierarchicalESGClassifier(**model_cfg)
    state = torch.load(model_dir / "best_model.pt", map_location="cpu")
    model.load_state_dict(state)
    model = model.float()  # some backbones (DeBERTa-v2) ship fp16 -> force consistent fp32 for inference
    model.to(device).eval()
    print(f"Model loaded from {model_dir / 'best_model.pt'}  |  device={device}")

    dataset = ESGEncoderDataset(samples, tokenizer, max_length=args.max_len, is_train=False,
                                prepend_company=prepend_company)
    loader  = DataLoader(dataset, batch_size=args.batch, shuffle=False,
                         collate_fn=ESGCollator(tokenizer, args.max_len),
                         num_workers=4, pin_memory=True)

    results: list[dict] = []
    sample_idx = 0
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            logits = model(ids, mask)
            probs = {f: torch.softmax(logits[f].float(), dim=-1) for f in FIELDS}
            for i in range(ids.size(0)):
                pred = {
                    field: IDX_TO_LABEL[field][logits[field][i].argmax().item()]
                    for field in FIELDS
                }
                pred = enforce_hierarchy(pred)
                result = dict(samples[sample_idx])
                result.update(pred)
                # per-class softmax probabilities (raw, before hierarchy) for ratio-matching
                result["_probs"] = {
                    f: {IDX_TO_LABEL[f][k]: round(probs[f][i][k].item(), 5) for k in range(probs[f].size(1))}
                    for f in FIELDS
                }
                results.append(result)
                sample_idx += 1

    # Write JSON
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Predictions → {out_path}")

    # Write CSV
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "promise_status", "verification_timeline",
                           "evidence_status", "evidence_quality"]
        )
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})
    print(f"CSV       → {csv_path}")

    # Evaluate if labels present
    if has_labels:
        metrics = evaluate_hybrid(samples, results)
        print(f"\nWeighted macro-F1: {metrics['final_weighted_score']:.4f}")
        for field in FIELDS:
            print(f"  {field}: {metrics['per_field'][field]['macro_f1']:.4f}")
        metrics_path = out_path.with_suffix(".metrics.json")
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"Metrics   → {metrics_path}")


if __name__ == "__main__":
    main()
