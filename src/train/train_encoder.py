"""
Hierarchical multi-head encoder classifier for VeriPromiseESG.

Architecture:
  hfl/chinese-roberta-wwm-ext-large  →  [CLS]  →  Dropout
      ↓               ↓                  ↓                ↓
  promise_status  verification_timeline  evidence_status  evidence_quality
  (2 classes)     (5 classes)            (3 classes)      (4 classes)

Hierarchical loss masking (applied at dataset __getitem__ time):
  promise_status == "No"  → mask all 3 downstream heads with ignore_index=-100
  evidence_status != "Yes" → mask evidence_quality head

Usage:
    # Primary: train on all 1k, eval on dedicated val set
    CUDA_VISIBLE_DEVICES=0 uv run python -m src.train.train_encoder \\
        src/train/configs/roberta-large-encoder.yaml \\
        --val data/raw/vpesg4k_val_1000.json

    # CV fold (hyperparameter search)
    CUDA_VISIBLE_DEVICES=0 uv run python -m src.train.train_encoder \\
        src/train/configs/roberta-large-encoder.yaml --fold 0
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.data.augment import load_synth_file
from src.data.normalize import load_and_normalize
from src.data.splits import make_splits
from src.data.text_clean import clean_text_cached
from src.eval import evaluate_hybrid
from src.infer.consistency import enforce_hierarchy
from src.train.label_schema import (
    FIELDS,
    FIELD_WEIGHTS,
    IDX_TO_LABEL,
    LABEL_LISTS,
    LABEL_TO_IDX,
    NUM_CLASSES,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _make_head(in_dim: int, out_dim: int, hidden: int | None, dropout: float) -> nn.Module:
    if hidden:
        return nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
    return nn.Linear(in_dim, out_dim)


class HeadAttentionPool(nn.Module):
    """Per-head learned attention over all token representations."""
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
        scores = self.v(hidden_states).squeeze(-1)              # [B, L]
        scores = scores.masked_fill(attention_mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1)                # [B, L]
        pooled = (weights.unsqueeze(-1) * hidden_states).sum(dim=1)  # [B, H]
        return pooled, weights


class HierarchicalESGClassifier(nn.Module):
    def __init__(
        self,
        encoder_name: str = "hfl/chinese-roberta-wwm-ext-large",
        dropout: float = 0.1,
        head_hidden_size: int | None = None,
        use_head_attention: bool = False,
        multi_sample_dropout: int = 1,
        esg_aux: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden = self.encoder.config.hidden_size
        self.use_head_attention = use_head_attention
        self.multi_sample_dropout_n = multi_sample_dropout
        self.esg_aux = esg_aux

        self.dropout = nn.Dropout(dropout)

        if use_head_attention:
            self.pool_promise_status        = HeadAttentionPool(hidden)
            self.pool_verification_timeline = HeadAttentionPool(hidden)
            self.pool_evidence_status       = HeadAttentionPool(hidden)
            self.pool_evidence_quality      = HeadAttentionPool(hidden)

        self.head_promise_status        = _make_head(hidden, NUM_CLASSES["promise_status"],        head_hidden_size, dropout)
        self.head_verification_timeline = _make_head(hidden, NUM_CLASSES["verification_timeline"], head_hidden_size, dropout)
        self.head_evidence_status       = _make_head(hidden, NUM_CLASSES["evidence_status"],       head_hidden_size, dropout)
        self.head_evidence_quality      = _make_head(hidden, NUM_CLASSES["evidence_quality"],      head_hidden_size, dropout)

        if esg_aux:
            # auxiliary multi-label E/S/G head, fed by the MEAN of the 4 classifier head reps
            self.head_esg_type = nn.Linear(hidden, 3)

    def _apply_head(self, head: nn.Module, rep: torch.Tensor) -> torch.Tensor:
        if self.multi_sample_dropout_n > 1 and self.training:
            return torch.stack(
                [head(self.dropout(rep)) for _ in range(self.multi_sample_dropout_n)]
            ).mean(0)
        return head(self.dropout(rep))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attn: bool = False,
    ):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state  # [B, L, H]

        attn = None
        if self.use_head_attention:
            ps_rep, ps_w = self.pool_promise_status(hidden, attention_mask)
            vt_rep, vt_w = self.pool_verification_timeline(hidden, attention_mask)
            es_rep, es_w = self.pool_evidence_status(hidden, attention_mask)
            eq_rep, eq_w = self.pool_evidence_quality(hidden, attention_mask)
            if return_attn:
                attn = {"promise_status": ps_w, "verification_timeline": vt_w,
                        "evidence_status": es_w, "evidence_quality": eq_w}
        else:
            ps_rep = vt_rep = es_rep = eq_rep = hidden[:, 0]  # shared CLS

        logits = {
            "promise_status":        self._apply_head(self.head_promise_status,        ps_rep),
            "verification_timeline": self._apply_head(self.head_verification_timeline, vt_rep),
            "evidence_status":       self._apply_head(self.head_evidence_status,       es_rep),
            "evidence_quality":      self._apply_head(self.head_evidence_quality,      eq_rep),
        }
        if return_attn:
            if attn is None:
                attn = {}
            if self.esg_aux:
                # feature = mean of the 4 head reps -> multi-label E/S/G logits
                esg_rep = torch.stack([ps_rep, vt_rep, es_rep, eq_rep], dim=0).mean(0)
                attn["esg_logits"] = self.head_esg_type(self.dropout(esg_rep))
            return logits, attn
        return logits


# ---------------------------------------------------------------------------
# Dataset & Collator
# ---------------------------------------------------------------------------

class ESGEncoderDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        tokenizer,
        max_length: int = 256,
        is_train: bool = True,
        attn_sup: bool = False,
        prepend_company: bool = False,
        esg_aux: bool = False,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_train = is_train
        self.attn_sup = attn_sup  # build per-head target attention masks from gold spans
        self.prepend_company = prepend_company  # add "公司：{company}。" prefix to input
        self.esg_aux = esg_aux  # build multi-label E/S/G target for the auxiliary head

    def __len__(self) -> int:
        return len(self.samples)

    def _span_mask(self, text: str, offsets: list, span_field: str) -> tuple[list, bool]:
        """Token-level 0/1 target mask: 1 for tokens overlapping the (｜-joined) gold span
        located in `text`. valid=False if no part is found (paraphrastic span)."""
        mask = [0.0] * len(offsets)
        found = False
        if not span_field:
            return mask, False
        for part in str(span_field).split("｜"):
            part = clean_text_cached(part.strip())
            if len(part) < 4:
                continue
            pos = text.find(part)
            if pos < 0:
                continue
            found = True
            a, b = pos, pos + len(part)
            for ti, (cs, ce) in enumerate(offsets):
                if ce > a and cs < b and ce > cs:  # token overlaps span (skip specials cs==ce==0)
                    mask[ti] = 1.0
        return mask, (found and any(mask))

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        text = clean_text_cached(s["data"])
        if self.prepend_company:
            # company is the same set across train/val/test -> learnable transferable prior.
            # prefix sits BEFORE the gold spans, so _span_mask's text.find still aligns.
            text = f"公司：{str(s.get('company', '') or '未知')}。{text}"
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
            return_offsets_mapping=self.attn_sup,
        )
        if self.attn_sup:
            offs = enc.pop("offset_mapping")
            prom_m, prom_v = self._span_mask(text, offs, s.get("promise_string", ""))
            evid_m, evid_v = self._span_mask(text, offs, s.get("evidence_string", ""))

        ps = LABEL_TO_IDX["promise_status"].get(s.get("promise_status", "Yes"), 0)
        vt = LABEL_TO_IDX["verification_timeline"].get(s.get("verification_timeline", "N/A"), 4)
        es = LABEL_TO_IDX["evidence_status"].get(s.get("evidence_status", "N/A"), 2)
        eq = LABEL_TO_IDX["evidence_quality"].get(s.get("evidence_quality", "N/A"), 3)

        if self.is_train:
            if s["promise_status"] == "No":
                vt = es = eq = -100
            elif s["evidence_status"] != "Yes":
                eq = -100

        item = {
            "input_ids":                   enc["input_ids"],
            "attention_mask":              enc["attention_mask"],
            "label_promise_status":        ps,
            "label_verification_timeline": vt,
            "label_evidence_status":       es,
            "label_evidence_quality":      eq,
        }
        if self.esg_aux:
            et = str(s.get("esg_type", "")).strip().replace("；", ";")
            parts = {p.strip().upper() for p in et.split(";") if p.strip()}
            tgt = [1.0 if c in parts else 0.0 for c in ("E", "S", "G")]
            item["esg_target"] = tgt
            item["esg_valid"]  = et not in ("", "N/A") and any(tgt)
        if self.attn_sup:
            # PS & VT supervised by promise span; ES & EQ by evidence span. Valid only when the
            # span was located AND the head's label is active (not masked).
            item["tgt_promise_status"]        = prom_m; item["val_promise_status"]        = prom_v
            item["tgt_verification_timeline"] = prom_m; item["val_verification_timeline"] = prom_v and vt != -100
            item["tgt_evidence_status"]       = evid_m; item["val_evidence_status"]       = evid_v and es != -100
            item["tgt_evidence_quality"]      = evid_m; item["val_evidence_quality"]      = evid_v and eq != -100
        return item


class ESGCollator:
    def __init__(self, tokenizer, max_length: int = 256) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        padded = self.tokenizer.pad(
            {
                "input_ids":      [f["input_ids"] for f in features],
                "attention_mask": [f["attention_mask"] for f in features],
            },
            padding="longest",
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = dict(padded)
        for key in (
            "label_promise_status",
            "label_verification_timeline",
            "label_evidence_status",
            "label_evidence_quality",
        ):
            batch[key] = torch.tensor([f[key] for f in features], dtype=torch.long)
        # Optional attention-supervision targets: pad per-token masks to batch length.
        if "tgt_promise_status" in features[0]:
            L = batch["input_ids"].shape[1]
            for head in FIELDS:
                tk, vk = f"tgt_{head}", f"val_{head}"
                batch[tk] = torch.tensor([f[tk][:L] + [0.0] * (L - len(f[tk][:L])) for f in features],
                                         dtype=torch.float)
                batch[vk] = torch.tensor([bool(f[vk]) for f in features], dtype=torch.bool)
        # Optional ESG-type auxiliary target (multi-label E/S/G).
        if "esg_target" in features[0]:
            batch["esg_target"] = torch.tensor([f["esg_target"] for f in features], dtype=torch.float)
            batch["esg_valid"]  = torch.tensor([bool(f["esg_valid"]) for f in features], dtype=torch.bool)
        return batch


# ---------------------------------------------------------------------------
# Class weights & sampler
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal loss with class weights and ignore_index support."""
    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Standard CE (handles ignore_index and class weights)
        ce = nn.CrossEntropyLoss(
            weight=self.weight,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )(logits, targets)

        if self.gamma == 0.0:
            mask = targets != self.ignore_index
            return ce[mask].mean() if mask.any() else ce.sum()

        # Compute p_t for focal modulation
        with torch.no_grad():
            probs = torch.softmax(logits, dim=-1)
            valid = targets.clone()
            valid[valid == self.ignore_index] = 0
            p_t = probs.gather(1, valid.unsqueeze(1)).squeeze(1)
            focal_weight = (1.0 - p_t) ** self.gamma

        mask = targets != self.ignore_index
        loss = (focal_weight * ce)[mask]
        return loss.mean() if loss.numel() > 0 else logits.sum() * 0.0


def compute_class_weights_per_head(
    samples: list[dict],
    device: torch.device,
    max_weight_ratio: float = 10.0,
) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for field, labels in LABEL_LISTS.items():
        eligible = (
            [s for s in samples if s["evidence_status"] == "Yes"]
            if field == "evidence_quality"
            else samples
        )
        counts = torch.zeros(NUM_CLASSES[field])
        for s in eligible:
            counts[LABEL_TO_IDX[field][s[field]]] += 1
        counts = torch.clamp(counts, min=1.0)
        w = len(eligible) / (counts * NUM_CLASSES[field])
        # Cap to prevent rare-class gradient explosion
        w = torch.clamp(w, max=w.min().item() * max_weight_ratio)
        weights[field] = w.to(device)
    return weights


def compute_sampler_weights(samples: list[dict]) -> torch.Tensor:
    keys = [(s["verification_timeline"], s["evidence_quality"]) for s in samples]
    freq: dict[tuple, int] = {}
    for k in keys:
        freq[k] = freq.get(k, 0) + 1
    total = len(samples)
    w = torch.tensor([total / freq[k] for k in keys], dtype=torch.float32)
    return w / w.sum() * len(w)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def compute_hierarchical_loss(
    logits: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    class_weights: dict[str, torch.Tensor],
    focal_gamma: float = 0.0,
    label_smoothing: float = 0.0,
    field_loss_weights: dict[str, float] | None = None,
) -> torch.Tensor:
    """If field_loss_weights is given, weight each head's loss by it (e.g. the
    competition field weights), aligning training with the weighted-macro-F1
    metric.  Otherwise all active heads are weighted equally."""
    device = next(iter(logits.values())).device
    total = torch.tensor(0.0, device=device)
    wsum = 0.0
    criterion = FocalLoss(gamma=focal_gamma, ignore_index=-100, label_smoothing=label_smoothing)
    for field in FIELDS:
        lbl = labels[field]
        if (lbl != -100).any():
            criterion.weight = class_weights[field]
            loss = criterion(logits[field], lbl)
            if not torch.isnan(loss):
                w = field_loss_weights[field] if field_loss_weights else 1.0
                total = total + w * loss
                wsum += w
    return total / max(wsum, 1e-8)


def consistency_penalty(logits: dict[str, torch.Tensor]) -> torch.Tensor:
    """Soft penalty for impossible label combinations (verified 0 in gold):
        PS=Yes  ->  VT must not be N/A
        ES=Yes  ->  EQ must not be N/A
    Penalizes the joint probability mass on the inconsistent pair, per sample.
    Index map: PS Yes=0; VT N/A=4; ES Yes=0; EQ N/A=3 (see label_schema LABEL_LISTS).
    """
    p_ps = torch.softmax(logits["promise_status"].float(), dim=-1)
    p_vt = torch.softmax(logits["verification_timeline"].float(), dim=-1)
    p_es = torch.softmax(logits["evidence_status"].float(), dim=-1)
    p_eq = torch.softmax(logits["evidence_quality"].float(), dim=-1)
    pen_vt = p_ps[:, 0] * p_vt[:, 4]   # P(PS=Yes) * P(VT=N/A)
    pen_eq = p_es[:, 0] * p_eq[:, 3]   # P(ES=Yes) * P(EQ=N/A)
    return (pen_vt + pen_eq).mean()


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: HierarchicalESGClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    class_weights: dict[str, torch.Tensor],
    device: torch.device,
    scaler: torch.amp.GradScaler,
    focal_gamma: float = 0.0,
    label_smoothing: float = 0.0,
    consistency_lambda: float = 0.0,
    field_loss_weights: dict[str, float] | None = None,
    use_amp: bool = True,
    attn_sup_lambda: float = 0.0,
    esg_aux_lambda: float = 0.0,
) -> float:
    import contextlib
    model.train()
    total_loss = 0.0
    for batch in loader:
        ids   = batch["input_ids"].to(device)
        mask  = batch["attention_mask"].to(device)
        lbls  = {
            "promise_status":        batch["label_promise_status"].to(device),
            "verification_timeline": batch["label_verification_timeline"].to(device),
            "evidence_status":       batch["label_evidence_status"].to(device),
            "evidence_quality":      batch["label_evidence_quality"].to(device),
        }
        amp_ctx = (torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp
                   else contextlib.nullcontext())
        need_aux = attn_sup_lambda > 0.0 or esg_aux_lambda > 0.0
        with amp_ctx:
            logits, attn = (model(ids, mask, return_attn=True)
                            if need_aux else (model(ids, mask), None))
            loss = compute_hierarchical_loss(logits, lbls, class_weights,
                                            focal_gamma=focal_gamma,
                                            label_smoothing=label_smoothing,
                                            field_loss_weights=field_loss_weights)
            if consistency_lambda > 0.0:
                loss = loss + consistency_lambda * consistency_penalty(logits)
            if attn_sup_lambda > 0.0 and attn is not None:
                aux = torch.tensor(0.0, device=device); naux = 0
                for head in FIELDS:
                    val = batch[f"val_{head}"].to(device)
                    if val.any():
                        tgt = batch[f"tgt_{head}"].to(device)
                        w = attn[head].float()
                        mass = (w * tgt).sum(dim=1).clamp_min(1e-8)   # attention mass on gold span
                        aux = aux + (-torch.log(mass)[val]).mean()
                        naux += 1
                if naux:
                    loss = loss + attn_sup_lambda * (aux / naux)
            if esg_aux_lambda > 0.0 and attn is not None and "esg_logits" in attn:
                ev = batch["esg_valid"].to(device)
                if ev.any():
                    et = batch["esg_target"].to(device)
                    esg_loss = nn.functional.binary_cross_entropy_with_logits(
                        attn["esg_logits"].float()[ev], et[ev], reduction="mean")
                    loss = loss + esg_aux_lambda * esg_loss
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(
    model: HierarchicalESGClassifier,
    val_samples: list[dict],
    loader: DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    all_preds: list[dict] = []
    sample_idx = 0
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            logits = model(ids, mask)
            bs = ids.size(0)
            for i in range(bs):
                pred = {
                    field: IDX_TO_LABEL[field][logits[field][i].argmax().item()]
                    for field in FIELDS
                }
                pred = enforce_hierarchy(pred)
                pred["id"] = val_samples[sample_idx]["id"]
                all_preds.append(pred)
                sample_idx += 1
    return evaluate_hybrid(val_samples, all_preds)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def run_training(
    train_samples: list[dict],
    val_samples: list[dict],
    config: dict,
    run_dir: Path,
) -> dict:
    seed = config.get("seed", 42)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder_name     = config.get("encoder_name", "hfl/chinese-roberta-wwm-ext-large")
    max_length       = config.get("max_seq_length", 256)
    batch_size       = config.get("batch_size", 32)
    lr               = config.get("learning_rate", 2e-5)
    weight_decay     = config.get("weight_decay", 0.01)
    num_epochs       = config.get("num_epochs", 10)
    patience         = config.get("patience", 3)
    warmup_frac      = config.get("warmup_fraction", 0.10)
    dropout          = config.get("dropout", 0.1)
    focal_gamma          = config.get("focal_gamma", 0.0)
    label_smoothing      = config.get("label_smoothing", 0.0)
    max_weight_ratio     = config.get("max_weight_ratio", 10.0)
    head_hidden_size     = config.get("head_hidden_size", None)
    use_head_attention   = config.get("use_head_attention", False)
    multi_sample_dropout = config.get("multi_sample_dropout", 1)
    consistency_lambda   = config.get("consistency_lambda", 0.0)
    attn_sup_lambda      = config.get("attn_sup_lambda", 0.0)
    esg_aux_lambda       = config.get("esg_aux_lambda", 0.0)
    prepend_company      = config.get("prepend_company", False)
    field_weighted_loss  = config.get("field_weighted_loss", False)
    use_amp              = config.get("use_amp", True)
    field_loss_weights   = FIELD_WEIGHTS if field_weighted_loss else None

    print(f"Encoder: {encoder_name}  |  device: {device}")
    print(f"train={len(train_samples)}  val={len(val_samples)}")
    print(f"focal_gamma={focal_gamma}  label_smoothing={label_smoothing}  "
          f"max_weight_ratio={max_weight_ratio}  head_hidden={head_hidden_size}  "
          f"head_attn={use_head_attention}  msd={multi_sample_dropout}")

    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    collator  = ESGCollator(tokenizer, max_length)

    train_ds = ESGEncoderDataset(train_samples, tokenizer, max_length, is_train=True,
                                 attn_sup=attn_sup_lambda > 0.0, prepend_company=prepend_company,
                                 esg_aux=esg_aux_lambda > 0.0)
    val_ds   = ESGEncoderDataset(val_samples,   tokenizer, max_length, is_train=False,
                                 prepend_company=prepend_company)

    sampler_w = compute_sampler_weights(train_samples)
    sampler   = WeightedRandomSampler(sampler_w, num_samples=len(sampler_w), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              collate_fn=collator, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              collate_fn=collator, num_workers=4, pin_memory=True)

    model = HierarchicalESGClassifier(
        encoder_name,
        dropout=dropout,
        head_hidden_size=head_hidden_size,
        use_head_attention=use_head_attention,
        multi_sample_dropout=multi_sample_dropout,
        esg_aux=esg_aux_lambda > 0.0,
    ).to(device)
    if not use_amp:
        model = model.float()  # some checkpoints (DeBERTa-v2) ship in fp16 -> force fp32 for non-amp training
    class_weights = compute_class_weights_per_head(train_samples, device, max_weight_ratio=max_weight_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps  = len(train_loader) * num_epochs
    warmup_steps = int(warmup_frac * total_steps)
    scheduler    = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    # GradScaler is for fp16; with bf16 it's unnecessary and breaks some models
    # (DeBERTa-v2 raises "Attempting to unscale FP16 gradients"). Allow disabling.
    scaler       = torch.amp.GradScaler("cuda", enabled=config.get("use_grad_scaler", True))

    run_dir.mkdir(parents=True, exist_ok=True)

    best_score  = -1.0
    best_state  = None
    no_improve  = 0
    history: list[dict] = []

    for epoch in range(num_epochs):
        train_loss   = train_one_epoch(model, train_loader, optimizer, scheduler,
                                       class_weights, device, scaler,
                                       focal_gamma=focal_gamma, label_smoothing=label_smoothing,
                                       consistency_lambda=consistency_lambda,
                                       field_loss_weights=field_loss_weights,
                                       use_amp=use_amp, attn_sup_lambda=attn_sup_lambda,
                                       esg_aux_lambda=esg_aux_lambda)
        val_results  = evaluate(model, val_samples, val_loader, device)
        score        = val_results["final_weighted_score"]

        per_field_f1 = {f: val_results["per_field"][f]["macro_f1"] for f in FIELDS}
        history.append({"epoch": epoch, "train_loss": train_loss,
                         "val_score": score, "per_field_f1": per_field_f1})

        field_tags = {"promise_status": "ps", "verification_timeline": "vt",
                      "evidence_status": "es", "evidence_quality": "eq"}
        print(f"Epoch {epoch+1:>2}/{num_epochs}  "
              f"loss={train_loss:.4f}  val={score:.4f}  "
              + "  ".join(f"{field_tags[f]}={per_field_f1[f]:.3f}" for f in FIELDS))

        # Per-class F1 for the two hardest fields
        for fld in ("verification_timeline", "evidence_quality"):
            rpt = val_results["per_field"][fld]["classification_report"]
            for cls, m in rpt.items():
                if isinstance(m, dict) and m.get("support", 0) > 0:
                    print(f"  {fld}/{cls}: F1={m['f1-score']:.3f} n={int(m['support'])}")

        if config.get("prepare", False):
            # PREPARE: no held-out val -> keep the FINAL epoch (overwrite every epoch, no early stop)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, run_dir / "best_model.pt")
            best_score = score
        elif score > best_score + 1e-4:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, run_dir / "best_model.pt")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    # Restore best, save tokenizer + model config
    if best_state:
        model.load_state_dict(best_state)
    tokenizer.save_pretrained(run_dir / "tokenizer")
    model_cfg = {
        "encoder_name": encoder_name,
        "dropout": dropout,
        "head_hidden_size": head_hidden_size,
        "use_head_attention": use_head_attention,
        "multi_sample_dropout": 1,  # always 1 at inference
        "prepend_company": prepend_company,
        "esg_aux": esg_aux_lambda > 0.0,
    }
    (run_dir / "model_config.json").write_text(json.dumps(model_cfg, indent=2))
    (run_dir / "history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False)
    )
    print(f"Best val score: {best_score:.4f}  →  {run_dir}")

    return {"best_val_score": best_score, "epochs_run": epoch + 1, "output_dir": str(run_dir)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="YAML config file")
    parser.add_argument("--val",  default=None, help="Dedicated val file (primary mode)")
    parser.add_argument("--fold", type=int, default=None, help="CV fold index (0-4)")
    parser.add_argument("--prepare", action="store_true",
                        help="PREPARE setting: fold ALL val into training (no held-out), use FINAL epoch.")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    out_dir = Path(config.get("output_dir", "runs/encoder_cv"))

    # Load training data
    train_samples = load_and_normalize(config["data_path"])
    for sp in config.get("synth_paths", []):
        if Path(sp).exists():
            train_samples = train_samples + load_synth_file(sp)
        else:
            print(f"Warning: synth path not found, skipping: {sp}")

    if args.prepare:
        # PREPARE setting: fold the ENTIRE val set into training (no held-out), train the full
        # epoch schedule and keep the FINAL epoch for prediction. For the final submission model.
        val_samples = load_and_normalize(args.val or "data/raw/vpesg4k_val_1000.json")
        train_samples = train_samples + val_samples
        config["prepare"] = True
        print(f"[PREPARE] train+synth+val = {len(train_samples)} samples; final epoch will be used")
        result = run_training(train_samples, val_samples, config, run_dir=out_dir)
        results = [result]
    elif args.val:
        # Primary mode: all train data + dedicated val file
        val_samples = load_and_normalize(args.val)

        val_train_frac = config.get("val_train_frac", 0.0)
        if val_train_frac > 0.0:
            # Split val by company: use (1 - val_train_frac) as held-out val,
            # rest absorbed into training.  StratifiedGroupKFold with n_splits
            # closest to 1/(1 - val_train_frac) gives the right ratio.
            n_splits = max(2, round(1.0 / (1.0 - val_train_frac)))
            # take the first fold's val portion as our held-out val
            (val_aug, val_held), *_ = make_splits(val_samples, n_splits=n_splits,
                                                   seed=config.get("seed", 42))
            train_samples = train_samples + val_aug
            val_samples = val_held
            print(f"Val split ({n_splits}-fold): {len(val_aug)} → train, "
                  f"{len(val_held)} → val  (total train now {len(train_samples)})")

        result = run_training(train_samples, val_samples, config, run_dir=out_dir)
        results = [result]

    else:
        # CV mode: GroupKFold splits on training data only
        real_samples = load_and_normalize(config["data_path"])
        synth = [s for s in train_samples if s not in real_samples]
        results = []
        for fold_idx, (tr, val_samples) in enumerate(make_splits(real_samples, seed=config.get("seed", 42))):
            if args.fold is not None and fold_idx != args.fold:
                continue
            print(f"\n=== Fold {fold_idx} ===")
            fold_train = tr + synth
            result = run_training(fold_train, val_samples, config,
                                  run_dir=out_dir / f"fold_{fold_idx}")
            result["fold"] = fold_idx
            results.append(result)

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Results → {results_path}")

    scores = [r["best_val_score"] for r in results]
    if len(scores) > 1:
        arr = torch.tensor(scores)
        print(f"CV mean={arr.mean():.4f}  std={arr.std():.4f}")


if __name__ == "__main__":
    main()
