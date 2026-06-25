# README

Submission code for **AI CUP 2026 / AIDEA "ESG Sustainability Commitment Verification"**.

| Field | Classes | Weight |
| --- | --- | --- |
| `promise_status` | `Yes`, `No` | 0.20 |
| `verification_timeline` | `already`, `within_2_years`, `between_2_and_5_years`, `more_than_5_years`, `N/A` | 0.15 |
| `evidence_status` | `Yes`, `No`, `N/A` | 0.30 |
| `evidence_quality` | `Clear`, `Not Clear`, `Misleading`, `N/A` | 0.35 |

The fields form a **biconditional hierarchy** (0 exceptions on 2000 labelled rows): a downstream
field is `N/A` **iff** its parent is negative (`promise_status=No` ⇒ all downstream `N/A`;
`evidence_status=No` ⇒ `evidence_quality=N/A`).

## Method

A **per-field plurality ensemble of attention-supervised RoBERTa encoders**
(`hfl/chinese-roberta-wwm-ext-large`) + post-processing, assembled into two ensembles that are
**hierarchy-gated-combined** field-by-field into the final submission.

**Attention supervision** is the key idea (`attn_sup_lambda` in `src/train/train_encoder.py`):
each per-field head pools tokens through its own attention, and an auxiliary loss pushes that
attention onto the field's gold rationale span (`promise_string` for PS/timeline,
`evidence_string` for evidence heads). It was our largest lever: **+0.023 solo / +0.021 ensemble**.

No generative LLM is used in the final predictor — QLoRA-SFT 7B–14B LLMs and RAG-LLM routing all
underperformed the encoders at this data scale. LLMs are used only *offline* (paraphrase
augmentation, pseudo-labels) and for one fact-extraction call feeding a timeline rule.

## Pipeline

**Offline — build once:**

1. Normalize labels.
2. Synthesize minority-class data + paraphrase-with-spans augmentation.
3. Train held-out encoders, then pseudo-label the test set (`gen_pseudo_labels.py`).
4. Train the final `--prepare` encoders on train + val + synth.
5. Per-encoder probabilities → `runs/<enc>/test_probs.json` (`infer_encoder.py`).
6. LLM timeline facts → `runs/vt_facts_test.json` (`vt_facts_qwen.py`).

**Assembly — per submission** (each field, independently):

1. Per-field plurality vote over the encoder pool.
2. Per-company `promise_status` ratio-match.
3. Keyword `promise_status` rules *(full post-processing only)*.
4. VT explicit-year override + "strategy-E".
5. Micro-variant B hierarchy resolution.
6. Keyword `evidence_status`/`evidence_quality` rules *(full only)*.

`--prepare` = final mode: fold validation into training (the hidden test is separate) and use the
final epoch. Held-out (non-`--prepare`) configs are included for honest CV and the pseudo-label
bootstrap.

**Post-processing levers** (each adds information the per-sample model can't see; rules that just
re-encode learned signal were rejected): (2) per-company PS Yes-rate is a better *ratio* estimate
than the prediction, +0.0032; (5) a downstream `N/A` on a positive-parent row is provably wrong →
replace with the field's own best real class (not a constant default), +0.0045; (3)(4)(6)
high-precision (≥0.9 flip) keyword + LLM-year rules.

**`evidence_quality=Misleading`** has 1 sample/split and is effectively undetectable (an LLM's
ranking is orthogonal to the gold label). The experimental flagger is **disabled by default**
(`build_submission.py` finds no `runs/misleading_test_flagged.json` → no flags — the exact state
that produced the 0.627 ensemble). This 1-sample class caps the practical ceiling at ~0.66.

## Layout

| Path | Contents |
| --- | --- |
| `src/data/` | `normalize`, `splits` (GroupKFold by company), `text_clean`, `augment` |
| `src/train/` | `train_encoder.py` (attention supervision), `label_schema`, `configs/*.yaml` |
| `src/infer/` | `consistency` (`enforce_hierarchy`), `vote` |
| `src/` | `eval.py` (weighted macro-F1), `submit.py` (format validator) |
| `scripts/` | `infer_encoder`, `gen_pseudo_labels`, `synth_*`, `paraphrase8_spans_gpt`, `vt_facts_qwen` + `local_llm`, `build_submission`, `combine_submissions` |
| `data/` | empty — code-only package; see `data/README.md` |

## Setup & run

**Install** the environment (single 24 GB GPU, Python 3.10):

```bash
uv sync
```

Place the official data under `data/raw/` (see `data/README.md`), then run the five stages.

**Step 1 — Normalize labels & build augmentation data**

```bash
uv run python -m src.data.normalize \
    --in data/raw/vpesg_4k_train_1000.json --out data/processed/train.jsonl
uv run python scripts/synth_within_2y.py          # minority-class: within_2_years
uv run python scripts/synth_not_clear.py          # minority-class: Not Clear
uv run python scripts/paraphrase8_spans_gpt.py    # paraphrase-with-spans (needs OPENAI_API_KEY)
```

**Step 2 — Pseudo-label the test set** (train held-out encoders, infer on test, then):

```bash
uv run python scripts/gen_pseudo_labels.py \
    --conf 0.8 --out data/synth/pseudo_test_c80.jsonl
```

**Step 3 — Train the final encoders** (`--prepare` = train+val, final epoch):

```bash
for c in src/train/configs/prep-*.yaml; do
    uv run python -m src.train.train_encoder "$c" --prepare
done
```

**Step 4 — Per-encoder probabilities + timeline facts:**

```bash
for r in runs/prep_*; do
    uv run python scripts/infer_encoder.py \
        --model "$r" --data data/raw/vpesg4k_test_2000.json --out "$r/test_probs.json"
done
uv run python scripts/vt_facts_qwen.py            # -> runs/vt_facts_test.json
```
