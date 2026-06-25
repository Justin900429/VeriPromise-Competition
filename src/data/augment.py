"""Paraphrase augmentation helpers for minority classes."""

from __future__ import annotations

import re
from pathlib import Path


# Simple regex-based date perturbation for within_2_years samples
_YEAR_RE = re.compile(r"(\d{4})\s*年")
_YEAR_RANGE_RE = re.compile(r"(\d+)\s*年內")

PARAPHRASE_SUBSTITUTIONS: list[tuple[str, str]] = [
    (r"2026\s*年前", "明年內"),
    (r"2026\s*年前", "兩年內"),
    (r"2026\s*年前", "短期內"),
    (r"2025\s*年底", "今年內"),
    (r"兩年內", "2年內"),
    (r"二年內", "兩年內"),
    (r"2\s*年內", "兩年內"),
]


def perturb_timeline_text(text: str) -> list[str]:
    """Return several short-horizon paraphrases of the input text."""
    results: list[str] = []
    for pattern, replacement in PARAPHRASE_SUBSTITUTIONS:
        new_text = re.sub(pattern, replacement, text)
        if new_text != text:
            results.append(new_text)
    return results or [text]


def load_synth_file(path: str | Path) -> list[dict]:
    import jsonlines

    path = Path(path)
    if not path.exists():
        return []
    with jsonlines.open(path) as reader:
        return list(reader)
